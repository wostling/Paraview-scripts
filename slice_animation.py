# ParaView macro: sweep a slice plane past the car and save it as an mp4
#
# How to use
#   1. Open the result and click Apply. The volume results are needed (arrays in the
#      air) as well as the car's surfaces, which show the macro where the car is.
#   2. Click the result in the Pipeline Browser and run this macro. If only one file
#      is open, you do not need to select it.
#   3. Click "Slice animation" in the Pipeline Browser, choose the settings in the
#      Properties panel and click Apply:
#        Variable      Velocity, Pressure or Cpt (total pressure coefficient)
#        Component     for velocity: Magnitude, X, Y or Z
#        Direction     the plane moves along X (front to rear), Y (from the symmetry
#                      plane outward) or Z (from the ground up)
#        Frames        number of frames. The video plays 30 per second, so 150 is 5 s.
#        Colormap, Custom Color Range   One range is used for the whole video.
#        Freestream Speed   only for Cpt. 0 reads it from the inlet.
#        Preview       moves the plane through the sweep, from 0 to 1
#   4. Click Export MP4. The window does not respond until the video is done. The file
#      goes next to the result, for example car_X_Cpt.mp4, and is never overwritten.
#      Export uses the settings that were last applied, so click Apply first.
#
#   The slices and the sweep stop 0.2 m ahead of the car, 1 m behind, 0.4 m to its
#   side and 0.4 m above it. At the symmetry plane and the ground they stop where the air does.
#   Messages are printed to View > Output Messages (or the Python Shell). Check there
#   that the car's size is right, and the freestream speed if you plot Cpt.
#   Before loading a saved state file that uses this, run this macro once so that
#   ParaView knows the filter.
#
# Axes: +X rearward, +Z up, +Y to the driver's right. Units are meters.
#
# Views: X slices are seen from behind, Y slices from the car's left with the nose on
#   the left, and Z slices from above with the nose on the left.
#
# Method
#   The mesh around the car is copied out once as tetrahedra, sorted along the sweep, so
#   each frame only looks at the cells near the plane. The next few slices are cut in the
#   background while a frame is drawn. Values are interpolated linearly. Cpt = (pressure + 0.5 rho V^2) / (0.5 rho Vinf^2), with gauge pressure. If the
#   selected data already has an array called Cpt, that one is shown instead.
#
# Writing the video: ParaView can only write mp4 itself on Windows. On Linux and macOS
#   this macro needs ffmpeg (on the PATH, or its location in FFMPEG below).

import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

import paraview
import paraview.simple
from paraview.simple import *

# ------------------------------------------------- settings for new plots ---
VARIABLE = 'Velocity'              # 'Velocity', 'Pressure' or 'Cpt'
DIRECTION = 'X'                    # 'X', 'Y' or 'Z'
FRAMES = 150
COLORMAP = 'Turbo'                 # one of the names in COLORMAPS below

# --------------------------------------- settings that are not in the panel ---
VELOCITY_ARRAY = 'velocity'        # array names. Capitals do not matter.
PRESSURE_ARRAY = 'pressure'
CPT_ARRAY = 'Cpt'
DENSITY = 1.225                    # kg/m^3, for Cpt

AHEAD, BEHIND = 0.2, 1.0           # how far the slices reach past the car, in meters
SIDE, ABOVE = 0.4, 0.4
CAR_BOUNDS = None                  # None finds the car from its surfaces. If that goes
                                   # wrong: (xmin, xmax, ymin, ymax, zmin, zmax)

OUTPUT_FOLDER = ''                 # '' = the folder of the result
VIDEO_SIZE = (1920, 1080)          # largest width and height, which shrink to fit the
                                   # slice. (1280, 720) draws and writes faster.
FFMPEG = ''                        # '' = look for it on the PATH
# ------------------------------------------------------------------------------

FPS = 30
VARIABLES = ['Velocity', 'Pressure', 'Cpt']          # same order as the menus
COMPONENTS = ['Magnitude', 'X', 'Y', 'Z']
DIRECTIONS = ['X', 'Y', 'Z']
COLORMAPS = ['Cool to Warm', 'Viridis', 'Plasma', 'Turbo', 'Jet', 'Rainbow Uniform',
             'Black-Body Radiation', 'Grayscale']

# The filter behind the plot. The macro hands it to ParaView as a plugin, which is
# what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import paraview
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkIdTypeArray, vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkCellTypes, vtkDataObject,
                                           vtkGenericCell, vtkPlane, vtkPolyData)
from vtkmodules.vtkFiltersCore import (vtkAppendPolyData, vtkCellDataToPointData,
                                       vtkClipPolyData)
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray


def leaves(data):
    if not data.IsA('vtkCompositeDataSet'):
        return [data]
    found = []
    it = data.NewIterator()
    it.InitTraversal()
    while not it.IsDoneWithTraversal():
        found.append(it.GetCurrentDataObject())
        it.GoToNextItem()
    return found


def dimension(block):
    """The highest cell dimension in a block: 3 for a volume, 2 for a surface."""
    types, cell, best = vtkCellTypes(), vtkGenericCell(), 0
    block.GetCellTypes(types)
    for i in range(types.GetNumberOfTypes()):
        cell.SetCellType(types.GetCellType(i))
        best = max(best, cell.GetCellDimension())
    return best


def box(blocks):
    b = np.array([block.GetBounds() for block in blocks]).reshape(-1, 3, 2)
    return b[:, :, 0].min(axis=0), b[:, :, 1].max(axis=0)


def ids(array):
    """Ids as numpy. Some versions store them in a form that must be copied first."""
    try:
        return vtk_to_numpy(array)
    except Exception:
        plain = vtkIdTypeArray()
        plain.DeepCopy(array)
        return vtk_to_numpy(plain)


def named(data, name):
    array = numpy_to_vtk(np.ascontiguousarray(data), deep=1)
    array.SetName(name)
    return array


def sides(xyz, low, high):
    """One bit for each face of the box that a point lies outside of."""
    code = np.zeros(len(xyz), np.uint8)
    for axis in range(3):
        code |= (xyz[:, axis] < low[axis]).astype(np.uint8) << (2 * axis)
        code |= (xyz[:, axis] > high[axis]).astype(np.uint8) << (2 * axis + 1)
    return code


# How each kind of cell splits into tetrahedra: tetrahedron, hexahedron, wedge, pyramid
# and the two tetrahedra with extra nodes, by their VTK numbers
TETS = {10: [(0, 1, 2, 3)],
        12: [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6),
             (0, 5, 1, 6)],
        13: [(0, 1, 2, 5), (0, 1, 5, 4), (0, 4, 5, 3)],
        14: [(0, 1, 2, 4), (0, 2, 3, 4)],
        24: [(0, 1, 2, 3)], 71: [(0, 1, 2, 3)]}


def with_point_data(block, wanted):
    """The block with the wanted arrays on its points, also when they are on its cells."""
    missing = [name for name in wanted if block.GetPointData().GetArray(name) is None
               and block.GetCellData().GetArray(name) is not None]
    if not missing:
        return block
    bare = block.NewInstance()
    bare.CopyStructure(block)
    for name in missing:
        bare.GetCellData().AddArray(block.GetCellData().GetArray(name))
    convert = vtkCellDataToPointData()
    convert.SetInputData(bare)
    convert.Update()
    both = block.NewInstance()
    both.ShallowCopy(block)
    for name in missing:
        both.GetPointData().AddArray(convert.GetOutput().GetPointData().GetArray(name))
    return both


def crop(block, low, high, wanted):
    """Points, tetrahedra and arrays of the cells that reach into the box."""
    block = with_point_data(block, wanted)
    xyz = vtk_to_numpy(block.GetPoints().GetData())
    cells = block.GetCells()
    corners, ends = ids(cells.GetConnectivityArray()), ids(cells.GetOffsetsArray())
    kinds = vtk_to_numpy(block.GetCellTypesArray())
    code, tets = sides(xyz, low, high), []
    for kind in np.flatnonzero(np.bincount(kinds)):
        if kind < 10:
            continue                                # points, lines and surfaces
        if kind not in TETS:
            raise RuntimeError('The mesh has cells of a kind this macro cannot cut: %s.'
                               % vtkCellTypes.GetClassNameFromTypeId(int(kind)))
        # The corners of all cells of this kind, one row for each cell
        size = max(max(tet) for tet in TETS[kind]) + 1
        same = np.flatnonzero(kinds == kind) if (kinds != kind).any() else None
        if same is None and ends[-1] == size * len(kinds):
            rows = corners.reshape(-1, size)
        else:
            first = ends[:-1] if same is None else ends[same]
            rows = np.stack([corners[first + i] for i in range(size)], axis=1)
        # A cell misses the box when all of its corners lie beyond the same face
        outside = code[rows[:, 0]]
        for i in range(1, size):
            outside = outside & code[rows[:, i]]
        rows = rows[outside == 0]
        tets += [rows[:, list(tet)] for tet in TETS[kind]]
    tets = np.concatenate(tets) if tets else np.zeros((0, 4), int)
    if not len(tets):
        return None
    used = np.zeros(len(xyz), bool)
    used[tets.ravel()] = True
    number = np.cumsum(used, dtype=np.int32) - 1
    arrays = {}
    for name in wanted:
        array = block.GetPointData().GetArray(name)
        if array is not None:
            arrays[name] = vtk_to_numpy(array)[used].astype(np.float32)
    return Piece(xyz[used].astype(np.float32), number[tets], arrays)


# For each combination of corners in front of the plane (as bits): a corner order that puts
# the lone one first, or the two in front before the two behind
ORDER = np.zeros((16, 4), int)
for combination in range(16):
    front = [i for i in range(4) if combination >> i & 1]
    behind = [i for i in range(4) if not combination >> i & 1]
    ORDER[combination] = behind + front if len(front) == 3 else front + behind
FRONT = np.array([bin(i).count('1') for i in range(16)])


class Piece:
    """Tetrahedra that can be cut quickly by planes normal to X, Y or Z."""

    BINS = 60000

    def __init__(self, xyz, tets, arrays):
        self.xyz, self.tets, self.arrays = xyz, tets, arrays
        self.sorted = {}

    def sort(self, axis):
        """Sorts the cells along an axis, in groups of similar size. A plane can then only
        meet a short run of each group, however large the biggest cells are."""
        if axis not in self.sorted:
            x = self.xyz[:, axis]
            first = x[self.tets[:, 0]]
            last = first
            for i in range(1, 4):
                corner = x[self.tets[:, i]]
                first, last = np.minimum(first, corner), np.maximum(last, corner)
            origin = float(first.min())
            step = (float(last.max()) - origin) / self.BINS or 1.0
            size = np.ceil(np.log2(np.maximum((last - first) / step, 1))).astype(np.uint8)
            place = ((first - origin) / step).astype(np.uint16)
            groups = []
            for k in np.flatnonzero(np.bincount(size)):
                members = np.flatnonzero(size == k)
                order = np.argsort(place[members], kind='stable')
                members = members[order]
                groups.append((2 ** int(k) + 2, place[members], self.tets[members]))
            self.sorted[axis] = origin, step, groups
        return self.sorted[axis]

    def cut(self, axis, position, value):
        """Triangles where the plane meets the cells: corners, values and connections."""
        origin, step, groups = self.sort(axis)
        at = (position - origin) / step
        near = []
        for reach, place, tets in groups:
            a, b = np.searchsorted(place, np.clip([at - reach, at + 2], 0, 65535)
                                   .astype(np.uint16))
            near.append(tets[a:b])
        tets = np.concatenate(near)
        ahead = self.xyz[:, axis][tets] - np.float32(position)
        front = ahead > 0
        code = front[:, 0] + 2 * front[:, 1] + 4 * front[:, 2] + 8 * front[:, 3]
        points, values, triangles, count = [], [], [], 0
        for lone in (True, False):
            use = np.flatnonzero(FRONT[code] % 2 == 1 if lone else FRONT[code] == 2)
            order = ORDER[code[use]]
            corner = np.take_along_axis(tets[use], order, axis=1)
            height = np.take_along_axis(ahead[use], order, axis=1)
            edges = ((0, 1), (0, 2), (0, 3)) if lone else ((0, 2), (0, 3), (1, 3), (1, 2))
            for i, j in edges:
                a, b = corner[:, i], corner[:, j]
                t = height[:, i] / (height[:, i] - height[:, j])
                xyz = self.xyz[a]
                xyz += t[:, None] * (self.xyz[b] - xyz)
                points.append(xyz)
                values.append(value[a] + t * (value[b] - value[a]))
            n = np.arange(count, count + len(use))
            m = len(use)
            for i, j, k in ((0, 1, 2),) if lone else ((0, 1, 2), (0, 2, 3)):
                triangles.append(np.stack([n + i * m, n + j * m, n + k * m], axis=1))
            count += len(edges) * m
        points = np.concatenate(points)
        points[:, axis] = position
        return points, np.concatenate(values), np.concatenate(triangles)


class Case:
    """The result around the car. Made once, so that each slice is quick."""

    def __init__(self, data, setup):
        volumes, surfaces = [], []
        for block in leaves(data):
            if block is None or not block.IsA('vtkDataSet') or not block.GetNumberOfCells():
                continue
            kind = dimension(block)
            if kind == 3:
                volumes.append(block)
            elif kind == 2:
                surfaces.append(block)
        if not volumes:
            raise RuntimeError(
                'The selected data has no volume cells, only surfaces. A slice through the '
                'air needs the volume results. Include the fluid volume in the export, or '
                'in your Extract Block.')
        self.low, self.high = box(volumes)          # of all the air
        self.names = self.match(volumes, setup)
        self.inlet = self.read_inlet(volumes)

        if setup.car_bounds:
            car = np.array(setup.car_bounds, float).reshape(3, 2).T
        else:
            car = [s for s in surfaces if self.on_car(s)]
            if not car:
                raise RuntimeError(
                    'Could not find the car, because the selected data has no car surfaces. '
                    'Include them, or set CAR_BOUNDS at the top of the macro.')
            car = box(car)
        size = car[1] - car[0]
        print('Car found: X %.3f to %.3f, Y %.3f to %.3f, Z %.3f to %.3f'
              % tuple(np.transpose(car).ravel()))
        if not 0.5 < size[0] < 10:
            print('  WARNING: the car is %.4g long. The distances around it are in meters, so '
                  'check the units and that only the car was found.' % size[0])
        self.near_low = np.maximum(self.low, [car[0][0] - setup.ahead, car[0][1] - setup.side,
                                              self.low[2]])
        self.near_high = np.minimum(self.high, [car[1][0] + setup.behind,
                                                car[1][1] + setup.side,
                                                car[1][2] + setup.above])
        # Half a car: Y sweeps start at the symmetry plane, on whichever side that is
        half_left = abs(self.high[1] - car[1][1]) < 0.02 * size[1] < car[0][1] - self.low[1]
        self.reverse = [False, bool(half_left), False]

        self.pieces = []
        for block in volumes:
            if not block.IsA('vtkUnstructuredGrid'):
                raise RuntimeError('Expected an unstructured mesh, but got ' +
                                   block.GetClassName() + '.')
            piece = crop(block, self.near_low, self.near_high, self.names.values())
            if piece is not None:
                self.pieces.append(piece)
        if not self.pieces:
            raise RuntimeError('There is no air around the car to slice.')
        self.limits, self.fields, self.waiting = {}, {}, {}
        self.workers = ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 1)))

    def on_car(self, block):
        """Leaves out the tunnel walls, inlet, outlet, symmetry plane and ground."""
        low, high = box([block])
        size, near = self.high - self.low, 1e-4 * (self.high - self.low)
        flat_ground = high[2] - self.low[2] < near[2]
        return not (high[0] - low[0] > 0.8 * size[0] or flat_ground
                    or low[0] < self.low[0] + near[0] or high[0] > self.high[0] - near[0]
                    or high[2] > self.high[2] - near[2])

    def match(self, volumes, setup):
        """The real names of the velocity, pressure and Cpt arrays, where there are any."""
        self.found = sorted({data.GetArrayName(k) or '' for block in volumes
                             for data in (block.GetPointData(), block.GetCellData())
                             for k in range(data.GetNumberOfArrays())})
        lower = {name.lower(): name for name in self.found}
        return {kind: lower[name.lower()] for kind, name in setup.arrays.items()
                if name.lower() in lower}

    def read_inlet(self, volumes):
        """Median speed and pressure on the upstream face of the domain."""
        speed, pressure = [], []
        for block in volumes:
            arrays = [block.GetPointData().GetArray(self.names.get(kind, ''))
                      for kind in ('Velocity', 'Pressure')]
            if any(array is None for array in arrays):
                continue
            x = vtk_to_numpy(block.GetPoints().GetData())[:, 0]
            at = np.flatnonzero(x < self.low[0] + 1e-4 * (self.high[0] - self.low[0]))
            speed.append(np.linalg.norm(vtk_to_numpy(arrays[0])[at], axis=1))
            pressure.append(vtk_to_numpy(arrays[1])[at])
        speed, pressure = (np.concatenate(a) if a else np.zeros(0) for a in (speed, pressure))
        return (float(np.median(speed)), float(np.median(pressure))) if len(speed) else None

    def ends(self, axis):
        """Start and end of the sweep, just inside the edges so there is air to cut."""
        a, b = self.near_low[axis], self.near_high[axis]
        a, b = a + 1e-3 * (b - a), b - 1e-3 * (b - a)
        return (b, a) if self.reverse[axis] else (a, b)

    def cut_pieces(self, axis, position, values):
        """The slice of each piece, and for each corner which edges it lies beyond."""
        low, high = self.near_low.copy(), self.near_high.copy()
        low[axis], high[axis] = -np.inf, np.inf     # rounding must not drop the slice
        cuts = [piece.cut(axis, position, value)
                for piece, value in zip(self.pieces, values)]
        return [(*cut, sides(cut[0], low, high)) for cut in cuts]

    def prepare(self, axis, positions, values):
        """Starts cutting the slices that come next, and forgets the ones gone by."""
        keys = [(axis, position, id(values)) for position in positions]
        self.waiting = {key: job for key, job in self.waiting.items() if key in keys}
        for key in keys:
            if key not in self.waiting:
                self.waiting[key] = self.workers.submit(self.cut_pieces, axis, key[1], values)

    def slice(self, axis, position, values, output):
        """Fills the output with the slice, trimmed to the box around the car."""
        for piece in self.pieces:
            piece.sort(axis)                        # before any work in the background
        job = self.waiting.pop((axis, position, id(values)), None)
        joined = vtkAppendPolyData()
        for cut in job.result() if job else self.cut_pieces(axis, position, values):
            for part in self.trim(axis, *cut):
                joined.AddInputData(part)
        count = joined.GetNumberOfInputConnections(0)
        if count == 1:
            output.ShallowCopy(joined.GetInputDataObject(0, 0))
        elif count:
            joined.Update()
            output.ShallowCopy(joined.GetOutput())

    def trim(self, axis, points, values, tri, code):
        a, b, c = code[tri[:, 0]], code[tri[:, 1]], code[tri[:, 2]]
        inside, crossing = (a | b | c) == 0, ((a | b | c) != 0) & ((a & b & c) == 0)
        whole = vtkPoints()
        whole.SetData(numpy_to_vtk(points, deep=1))
        scalars = named(values.astype(np.float32), 'Slice value')
        for group in (inside, crossing):
            if not group.any():
                continue
            part, cells = vtkPolyData(), vtkCellArray()
            cells.SetData(3, numpy_to_vtkIdTypeArray(tri[group].astype(np.int64).ravel(),
                                                     deep=1))
            part.SetPoints(whole)
            part.GetPointData().SetScalars(scalars)
            part.SetPolys(cells)
            if group is crossing:
                for other in {0, 1, 2} - {axis}:
                    for edge, sign in ((self.near_low, 1.0), (self.near_high, -1.0)):
                        plane, clip = vtkPlane(), vtkClipPolyData()
                        origin, normal = [0.0] * 3, [0.0] * 3
                        origin[other], normal[other] = edge[other], sign
                        plane.SetOrigin(origin)
                        plane.SetNormal(normal)
                        clip.SetInputData(part)
                        clip.SetClipFunction(plane)
                        clip.Update()
                        part = clip.GetOutput()
            yield part

    def values(self, *choice):
        """The chosen variable on the points of each piece. The last one is kept."""
        if choice not in self.fields:
            self.fields = {choice: [self.compute(piece, *choice) for piece in self.pieces]}
        return self.fields[choice]

    def compute(self, piece, variable, component, speed, density):
        def get(kind):
            if kind not in self.names:
                raise RuntimeError('There is no %s array in the volume. It has: %s. Set the '
                                   'names at the top of the macro.'
                                   % (kind.lower(), ', '.join(filter(None, self.found))))
            if self.names[kind] not in piece.arrays:
                raise RuntimeError('A part of the volume has no %s array.' % kind.lower())
            return piece.arrays[self.names[kind]]

        if variable == 'Pressure' or variable == 'Cpt' and 'Cpt' in self.names:
            return get(variable)
        velocity = get('Velocity')
        if variable == 'Velocity' and component:
            return velocity[:, component - 1]
        squared = np.einsum('ij,ij->i', velocity, velocity)
        if variable == 'Velocity':
            return np.sqrt(squared)
        dynamic = 0.5 * density * speed ** 2
        return ((get('Pressure') + 0.5 * density * squared) / dynamic).astype(np.float32)

    def color_limits(self, *choice):
        """A range that suits the whole region, so the same one is used for every direction.
        Leaves out the 1% of the air with the most extreme values."""
        if choice[0] == 'Cpt':
            return 0.0, 1.0
        if choice not in self.limits:
            low, high = self.near_low, self.near_high
            values, sizes = [], []
            for piece, value in zip(self.pieces, self.values(*choice)):
                every = max(1, len(piece.tets) // 500000)       # a sample will do
                some = piece.tets[::every]
                corner = piece.xyz[some].astype(float)
                middle = corner.mean(axis=1)
                inside = ((middle >= low) & (middle <= high)).all(axis=1)
                corner, some = corner[inside], some[inside]
                a, b, c = (corner[:, i] - corner[:, 0] for i in (1, 2, 3))
                sizes.append(every * np.abs(np.einsum('ij,ij->i', a, np.cross(b, c))))
                values.append(value[some].mean(axis=1))
            values, sizes = np.concatenate(values), np.concatenate(sizes)
            order = np.argsort(values)
            share = np.cumsum(sizes[order]) / sizes.sum()
            low, high = values[order][np.searchsorted(share, (0.005, 0.995))]
            if choice[:2] == ('Velocity', 0):
                low = 0.0
            self.limits[choice] = float(low), float(high if high > low else low + 1.0)
        return self.limits[choice]


# The Properties panel, from top to bottom
PANEL = """
        <IntVectorProperty name="Variable" command="SetVariable"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            VARIABLE_ENTRIES
          </EnumerationDomain>
        </IntVectorProperty>
        <IntVectorProperty name="Component" command="SetComponent"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            COMPONENT_ENTRIES
          </EnumerationDomain>
          <Documentation>Only used for velocity.</Documentation>
        </IntVectorProperty>
        <IntVectorProperty name="Direction" command="SetDirection"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            DIRECTION_ENTRIES
          </EnumerationDomain>
        </IntVectorProperty>
        <IntVectorProperty name="Frames" command="SetFrames"
                           number_of_elements="1" default_values="150">
          <IntRangeDomain name="range" min="2" max="900"/>
          <Documentation>The video plays 30 frames per second.</Documentation>
        </IntVectorProperty>
        <IntVectorProperty name="Colormap" command="SetColormap"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            COLORMAP_ENTRIES
          </EnumerationDomain>
        </IntVectorProperty>
        <IntVectorProperty name="UseCustomColorRange" label="Use Custom Color Range"
                           command="SetUseCustomColorRange"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>
        <DoubleVectorProperty name="CustomColorRange" label="Custom Color Range"
                              command="SetCustomColorRange"
                              number_of_elements="2" default_values="0 1"/>
        <DoubleVectorProperty name="FreestreamSpeed" label="Freestream Speed"
                              command="SetFreestreamSpeed"
                              number_of_elements="1" default_values="0">
          <Documentation>Only used for Cpt. 0 reads it from the inlet.</Documentation>
        </DoubleVectorProperty>
        <DoubleVectorProperty name="Preview" command="SetPreview"
                              number_of_elements="1" default_values="0.5">
          <DoubleRangeDomain name="range" min="0" max="1"/>
          <Documentation>Where the plane is in the sweep.</Documentation>
        </DoubleVectorProperty>
        <Property name="ExportMP4" label="Export MP4" command="ExportMP4"
                  panel_widget="command_button"/>"""


def setter(name):
    """A method that ParaView calls when a setting changes."""
    def change(self, *value):
        value = value if len(value) > 1 else value[0]
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()
    return change


@smproxy.filter(name='SliceAnimation', label='Slice Animation')
@smproperty.xml(PANEL)
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class SliceAnimation(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=1, outputType='vtkPolyData')
        # ParaView replaces these with the values in the panel
        self.variable = self.component = self.direction = self.colormap = self.custom = 0
        self.frames, self.limits, self.speed, self.preview = 150, (0.0, 1.0), 0.0, 0.5
        self.case = self.stamp = self.said = None

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    SetVariable, SetComponent = setter('variable'), setter('component')
    SetDirection, SetFrames = setter('direction'), setter('frames')
    SetColormap, SetPreview = setter('colormap'), setter('preview')
    SetUseCustomColorRange, SetCustomColorRange = setter('custom'), setter('limits')
    SetFreestreamSpeed = setter('speed')

    def ExportMP4(self):
        paraview.slice_animation.export()           # defined in the macro

    def freestream(self, setup):
        """The speed that Cpt is based on, reported once."""
        if self.speed > 0:
            return self.speed
        if self.case.inlet is None or not self.case.inlet[0] > 0:
            raise RuntimeError('Could not read the freestream speed from the inlet. Type it '
                               'into Freestream Speed.')
        speed, pressure = self.case.inlet
        if self.said != self.stamp:
            self.said = self.stamp
            print('Cpt uses a freestream speed of %.4g m/s, read from the inlet, and a '
                  'density of %.4g kg/m^3.' % (speed, setup.density))
            if abs(pressure) > 5 * 0.5 * setup.density * speed ** 2:
                print('  WARNING: the inlet pressure is %.4g Pa. Cpt needs gauge pressure.'
                      % pressure)
        return speed

    def RequestData(self, request, inputs, outputs):
        if self.custom and self.limits[1] <= self.limits[0]:
            raise RuntimeError('Custom color range: the maximum must be above the minimum.')
        setup = paraview.slice_animation
        data = vtkDataObject.GetData(inputs[0], 0)
        stamp = [(b.GetAddressAsString('vtkObject'), b.GetMTime())
                 for b in leaves(data) if b is not None]
        stamp.append(setup.key)
        if self.stamp != stamp:                     # new data or settings
            self.case = None                        # frees the old one first
            self.case, self.stamp = Case(data, setup), stamp
        case, variable = self.case, setup.variables[self.variable]
        speed = 0.0
        if variable == 'Cpt' and 'Cpt' not in case.names:
            speed = self.freestream(setup)
        choice = (variable, self.component if variable == 'Velocity' else 0, speed,
                  setup.density)

        start, stop = case.ends(self.direction)

        def place(part):
            return start + part * (stop - start)

        position, values = place(self.preview), case.values(*choice)
        plot = vtkPolyData.GetData(outputs, 0)
        case.slice(self.direction, position, values, plot)
        # During an export, the macro lists which slices come next
        case.prepare(self.direction, [place(part) for part in setup.upcoming], values)
        limits = self.limits if self.custom else case.color_limits(*choice)
        for name, numbers in (('Color limits', limits), ('Position', [position]),
                              ('Region', np.transpose([case.near_low, case.near_high]).ravel())):
            for i, number in enumerate(numbers):
                plot.GetFieldData().AddArray(named(np.array([number], float),
                                                   '%s %d' % (name, i)))
        return 1
'''


def menu(names):
    return '\n'.join('<Entry value="%d" text="%s"/>' % item for item in enumerate(names))


def load_filter():
    # The filter reads its settings from here, so editing this file takes effect
    # without restarting ParaView
    old = getattr(paraview, 'slice_animation', None)
    paraview.slice_animation = types.SimpleNamespace(
        upcoming=[],
        views=old.views if old else {},             # one for each animation in the pipeline
        arrays={'Velocity': VELOCITY_ARRAY, 'Pressure': PRESSURE_ARRAY, 'Cpt': CPT_ARRAY},
        variables=VARIABLES, density=DENSITY, ahead=AHEAD, behind=BEHIND, side=SIDE,
        above=ABOVE, car_bounds=CAR_BOUNDS, export=export)
    paraview.slice_animation.key = (VELOCITY_ARRAY, PRESSURE_ARRAY, CPT_ARRAY, AHEAD, BEHIND,
                                    SIDE, ABOVE, CAR_BOUNDS)
    if not hasattr(paraview.simple, 'SliceAnimation'):
        code = FILTER_PLUGIN
        for word, names in (('VARIABLE', VARIABLES), ('COMPONENT', COMPONENTS),
                            ('DIRECTION', DIRECTIONS), ('COLORMAP', COLORMAPS)):
            code = code.replace(word + '_ENTRIES', menu(names))
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'slice_animation_filter.py')
        with open(path, 'w') as f:
            f.write(code)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def origin_file(source):
    """The proxy of the file that a source comes from."""
    proxy = source.SMProxy
    while proxy.GetProperty('Input') and proxy.GetProperty('Input').GetNumberOfProxies():
        proxy = proxy.GetProperty('Input').GetProxy(0)
    return proxy


def file_name(source):
    proxy = servermanager._getPyProxy(origin_file(source))
    for name in ('CaseFileName', 'FileName'):
        if proxy.SMProxy.GetProperty(name):
            value = proxy.GetPropertyValue(name)
            return value if isinstance(value, str) else value[0]
    return ''


def is_ours(source):
    return source is not None and source.SMProxy.GetXMLName() == 'SliceAnimation'


def pick_result():
    """The selected result, or the only file open."""
    source = GetActiveSource()
    if source is None or is_ours(source) or source.SMProxy.GetXMLName() == 'Text':
        files = [s for s in GetSources().values()
                 if file_name(s) and origin_file(s) is s.SMProxy]
        if len(files) != 1:
            raise RuntimeError('Click the result to animate in the Pipeline Browser, then run '
                               'this macro again.')
        source = files[0]
    return source


def check_time():
    """Runs saved with several steps open on the first one, which is rarely wanted."""
    steps = GetTimeKeeper().TimestepValues
    if hasattr(steps, '__len__') and len(steps) > 1 and GetTimeKeeper().Time < steps[-1]:
        print('  NOTE: the file holds several time steps and ParaView is not on the last '
              'one. Use the Last Frame button to see the final result.')


def field(plot, name, count):
    """Numbers that the filter stored with the slice."""
    info = plot.GetDataInformation().DataInformation.GetFieldDataInformation()
    arrays = [info.GetArrayInformation('%s %d' % (name, i)) for i in range(count)]
    return None if any(a is None for a in arrays) else [a.GetComponentRange(0)[0] for a in arrays]


def setting(plot, name):
    return plot.SMProxy.GetProperty(name).GetElement(0)


def title(plot):
    variable = VARIABLES[setting(plot, 'Variable')]
    if variable == 'Velocity':
        part = setting(plot, 'Component')
        return 'Velocity %s (m/s)' % (COMPONENTS[part] if part else 'magnitude')
    return 'Pressure (Pa)' if variable == 'Pressure' else 'Cpt'


def apply_colormap(colors, name):
    """Apply a preset. Some have a longer name in ParaView 5."""
    presets = paraview.servermanager.vtkSMTransferFunctionPresets
    presets = presets.GetInstance() if hasattr(presets, 'GetInstance') else presets()
    if not presets.HasPreset(name):
        name += ' (matplotlib)'
    colors.ApplyPreset(name, True)


def show_slice(plot, view, label):
    """Draw the slice, legend and position in a view."""
    shown = Show(plot, view)
    shown.Representation = 'Surface'
    ColorBy(shown, ('POINTS', 'Slice value'), separate=True)
    colors = GetColorTransferFunction('Slice value', shown, separate=True)
    colors.AutomaticRescaleRangeMode = 'Never'
    shown.Ambient, shown.Diffuse, shown.Specular = 1.0, 0.0, 0.0    # exact colors
    legend = GetScalarBar(colors, view)
    legend.Visibility = 1
    legend.WindowLocation = 'Any Location'
    legend.Orientation = 'Horizontal'
    legend.Position = [0.25, 0.02]
    legend.ScalarBarLength = 0.5
    legend.HorizontalTitle = 1
    # Newer versions write number formats as {:.3g} instead of %.3g
    legend.RangeLabelFormat = '{:.3g}' if '{' in legend.RangeLabelFormat else '%.3g'
    words = Show(label, view)
    words.WindowLocation = 'Upper Center'
    words.FontSize = 18
    view.InteractionMode = '2D'
    view.OrientationAxesVisibility = 0
    return colors, legend


def aim_camera(view, plot, across, up, center_shift=0.0, scale=None):
    """Look straight at the slice. The camera stays put during the sweep."""
    b, axis = field(plot, 'Region', 6), setting(plot, 'Direction')
    middle = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
    middle[2 if axis != 2 else 1] += center_shift
    far = 2 * max(b[2 * i + 1] - b[2 * i] for i in range(3))
    eye = list(middle)
    eye[axis] += -far if axis == 1 else far
    view.CameraFocalPoint = middle
    view.CameraPosition = eye
    view.CameraViewUp = [0.0, 0.0, 1.0] if axis != 2 else [0.0, 1.0, 0.0]
    view.CameraParallelProjection = 1
    width, height = view.ViewSize
    view.CameraParallelScale = scale or 0.62 * max(up, across * height / max(width, 1))


def slice_size(plot):
    """Width and height of the slices as seen by the camera."""
    b, axis = field(plot, 'Region', 6), setting(plot, 'Direction')
    size = [b[2 * i + 1] - b[2 * i] for i in range(3)]
    return ((size[1], size[2]), (size[0], size[2]), (size[0], size[1]))[axis]


def follow_settings(view, plot, label, colors, legend):
    """Keep the preview in step with the settings after each Apply."""
    last = {}

    def refresh(*_):
        if last.get('busy'):               # the update below calls this again
            return
        last['busy'] = True
        plot.UpdatePipeline()              # the event can come before the new numbers
        last['busy'] = False
        limits = field(plot, 'Color limits', 2)
        if limits is None:
            return
        # Only touch what changed, so edits made in the Color Map Editor survive
        if last.get('colormap') != setting(plot, 'Colormap'):
            last['colormap'] = setting(plot, 'Colormap')
            apply_colormap(colors, COLORMAPS[last['colormap']])
        if last.get('limits') != (title(plot), limits):
            last['limits'] = title(plot), limits
            colors.RescaleTransferFunction(*limits)
            legend.Title, legend.ComponentTitle = title(plot), ''
        axis = setting(plot, 'Direction')
        label.Text = '%s = %.3f m' % (DIRECTIONS[axis], field(plot, 'Position', 1)[0])
        if last.get('axis') != axis:
            last['axis'] = axis
            aim_camera(view, plot, *slice_size(plot))

    refresh()
    plot.SMProxy.AddObserver('UpdateEvent', refresh)


# ------------------------------------------------------------------- the video ---
def find_ffmpeg():
    if FFMPEG:
        return FFMPEG
    found = shutil.which('ffmpeg')
    if not found:
        # ParaView started from the macOS dock does not see the usual PATH
        for path in ('/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'):
            found = found or (path if os.path.exists(path) else None)
    return found


class ParaViewWriter:
    """The mp4 writer that comes with ParaView, on Windows only."""

    def __init__(self, make, path, bit_rate):
        self.writer = make()
        self.writer.SetFileName(path)
        self.writer.SetRate(FPS)
        if hasattr(self.writer, 'SetBitRate'):
            self.writer.SetBitRate(bit_rate)
        self.started = False

    def add(self, image):
        self.writer.SetInputData(image)
        if not self.started:
            self.writer.Start()
            self.started = True
        self.check()
        self.writer.Write()
        self.check()

    def check(self):
        if self.writer.GetErrorCode():
            raise RuntimeError('ParaView could not write the mp4. Installing ffmpeg and '
                               'setting FFMPEG at the top of the macro avoids its writer.')

    def close(self):
        if self.started:
            self.writer.End()


class FfmpegWriter:
    """Sends the frames straight to ffmpeg, which encodes while ParaView draws."""

    def __init__(self, program, path, bit_rate):
        self.command = [program, '-y', '-loglevel', 'error', '-f', 'rawvideo',
                        '-pix_fmt', 'rgb24', '-s', '%dx%d', '-r', str(FPS), '-i', '-',
                        '-vf', 'vflip', '-an', '-pix_fmt', 'yuv420p', '-b:v', str(bit_rate),
                        '-movflags', '+faststart', path]
        self.process = None

    def add(self, image):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        if self.process is None:
            size = image.GetDimensions()[:2]
            command = [c % size if c == '%dx%d' else c for c in self.command]
            self.log = tempfile.TemporaryFile()
            hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)     # no console on Windows
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self.log,
                                            stdout=self.log, creationflags=hidden)
        try:
            self.process.stdin.write(vtk_to_numpy(image.GetPointData().GetScalars()).tobytes())
        except OSError:
            self.close()                    # raises with what ffmpeg said

    def close(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        try:
            process.stdin.close()
        except OSError:
            pass
        if process.wait():
            self.log.seek(0)
            raise RuntimeError('ffmpeg could not write the video: ' +
                               self.log.read().decode(errors='replace').strip())


def make_writer(path):
    bit_rate = 12000000
    try:
        from vtkmodules.vtkIOMovie import vtkMP4Writer
    except ImportError:
        vtkMP4Writer = None
    if vtkMP4Writer and not FFMPEG:
        return ParaViewWriter(vtkMP4Writer, path, bit_rate)
    program = find_ffmpeg()
    if not program:
        raise RuntimeError('This ParaView cannot write mp4 files by itself. Install ffmpeg, or '
                           'set FFMPEG at the top of the macro to its location.')
    return FfmpegWriter(program, path, bit_rate)


def output_path(plot):
    source = file_name(plot)
    folder = OUTPUT_FOLDER or os.path.dirname(source) or os.path.expanduser('~')
    name = VARIABLES[setting(plot, 'Variable')]
    if name == 'Velocity' and setting(plot, 'Component'):
        name += COMPONENTS[setting(plot, 'Component')]
    stem = '_'.join([os.path.splitext(os.path.basename(source))[0] or 'slice',
                     DIRECTIONS[setting(plot, 'Direction')], name])
    path, number = os.path.join(folder, stem + '.mp4'), 1
    while os.path.exists(path):
        number += 1
        path = os.path.join(folder, '%s_%d.mp4' % (stem, number))
    return path


def video_layout(across, up):
    """Image size, and pixels per meter, for a slice with room for the text and legend."""
    top, bottom, side = 70, 130, 40
    width, height = VIDEO_SIZE
    scale = min((width - 2 * side) / across, (height - top - bottom) / up)
    width = min(width, max(int(across * scale) + 2 * side, 900))
    height = min(height, int(up * scale) + top + bottom)
    # Video formats need even sizes
    return (width // 4 * 4, height // 4 * 4), scale, (bottom - top) / 2 / scale


def export():
    """Draw every frame and write the mp4. Returns its path."""
    began = time.time()
    plot = GetActiveSource()
    if not is_ours(plot):
        raise RuntimeError('Click "Slice animation" in the Pipeline Browser first.')
    plot.UpdatePipeline()
    if field(plot, 'Region', 6) is None:
        raise RuntimeError('There is no slice to export. See the message above.')
    view = paraview.slice_animation.views.get(plot.SMProxy.GetGlobalID())
    if view is None or view not in GetRenderViews():
        raise RuntimeError('The view of this animation was closed. Run the macro again.')
    path, frames, preview = output_path(plot), setting(plot, 'Frames'), plot.Preview
    writer = make_writer(path)
    size, scale, shift = video_layout(*slice_size(plot))
    camera = {name: getattr(view, name) for name in (
        'CameraPosition', 'CameraFocalPoint', 'CameraViewUp', 'CameraParallelScale',
        'CameraParallelProjection')}
    camera = {name: value if isinstance(value, (int, float)) else list(value)
              for name, value in camera.items()}
    window, before = view.SMProxy.GetRenderWindow(), list(view.ViewSize)
    done, spent = False, [0.0] * 3
    try:
        # Draw in the background at the size of the video, whatever size the view has
        window.SetUseOffScreenBuffers(True)
        view.ViewSize = size
        aim_camera(view, plot, *slice_size(plot), center_shift=-shift,
                   scale=size[1] / 2 / scale)
        for frame in range(frames):
            paraview.slice_animation.upcoming = [
                later / (frames - 1) for later in range(frame + 1, min(frame + 5, frames))]
            marks = [time.time()]
            plot.Preview = frame / (frames - 1)
            plot.UpdatePipeline()                   # also updates the position label
            marks.append(time.time())
            image = view.SMProxy.CaptureWindow(1)   # this also renders
            marks.append(time.time())
            writer.add(image)
            marks.append(time.time())
            spent = [s + b - a for s, a, b in zip(spent, marks, marks[1:])]
        writer.close()
        done = True
    finally:
        if not done:
            try:
                writer.close()
            except Exception:
                pass                        # the first error is the one to report
            if os.path.exists(path):
                os.remove(path)             # half a video
        paraview.slice_animation.upcoming = []
        window.SetUseOffScreenBuffers(False)
        view.ViewSize = before
        plot.Preview = preview
        plot.UpdatePipeline()
        for name, value in camera.items():
            setattr(view, name, value)
        Render(view)
    print('Saved %s (%d frames, %.1f s of video)' % (path, frames, frames / FPS))
    print('  Took %.0f s: %.0f s slicing, %.0f s drawing, %.0f s writing the video.'
          % (time.time() - began, *spent))
    return path


def main():
    result = pick_result()
    load_filter()
    check_time()
    plot = paraview.simple.SliceAnimation(registrationName='Slice animation', Input=result)
    plot.Variable, plot.Direction, plot.Colormap = VARIABLE, DIRECTION, COLORMAP
    plot.Frames = FRAMES
    plot.UpdatePipeline()
    if field(plot, 'Region', 6) is None:
        Delete(plot)
        raise RuntimeError('No slice was made. See the message above.')

    layout = CreateLayout(name='Slice animation')
    view = CreateView('RenderView')
    if GetLayout(view) is not None:
        GetLayout(view).RemoveView(view)
    layout.AssignView(0, view)
    label = Text(registrationName='Slice position')
    colors, legend = show_slice(plot, view, label)
    paraview.slice_animation.views[plot.SMProxy.GetGlobalID()] = view
    follow_settings(view, plot, label, colors, legend)
    SetActiveView(view)                    # brings its layout to the front
    SetActiveSource(plot)                  # so the settings are on screen
    Render(view)
    return plot


main()
