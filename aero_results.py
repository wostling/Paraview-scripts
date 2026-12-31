# ParaView macro: aero coefficients, front wing image and slice videos of one run
#
# How to use
#   1. Open the result and click Apply. Keep the air volume and all the surfaces.
#   2. Click the result in the Pipeline Browser and run this macro. If only one file is
#      open, you do not need to select it. The coefficients are written right away.
#   3. For the pictures, click "Aero results" in the Pipeline Browser, tick what you
#      want in the Properties panel, click Apply, then click Write Results:
#        Front Wing Image     wall shear stress with LIC lines, from above and below
#        Car Cp Images        pressure coefficient on the car, from five sides
#        Cpt Animation        total pressure coefficient on a plane moving along X
#        Velocity Animation   the same for the velocity magnitude
#        Pressure Animation   the same for the pressure
#        Freestream Speed     0 reads it from the inlet
#        Output Folder        starts as "aero_results", next to the result
#      ParaView does not respond until everything is written. Ticking several
#      animations at once is quicker than making them one by one.
#
#   The files are named after the result, for example car_forces.txt and car_Cpt.mp4.
#   Running the macro again on the same result REPLACES its files.
#   Messages are printed to View > Output Messages (or the Python Shell).
#   Before loading a saved state file that uses this, run this macro once so that
#   ParaView knows the filter.
#
# Axes: +X rearward, +Z up, +Y to the driver's right. Mesh in meters, forces in N. The
#   origin is on the ground, on the car's centerline, below the front axle.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   ClA, CdA       = force / (0.5 rho V^2). Negative ClA is downforce.
#   moment         = sum of (position - front axle) x force. +My is nose up.
#   aero balance   = front downforce / total downforce, where the
#                    rear downforce = pitch moment / wheelbase
#   Cp             = pressure / (0.5 rho V^2), with gauge pressure
#   Cpt            = (pressure + 0.5 rho v^2) / (0.5 rho V^2), with gauge pressure
#   Only half the car is simulated, so forces, moments and coefficients are given both
#   doubled, for the full car, and as simulated (see HALF_CAR).
#   The full car is the sum of the five parts in PARTS below.
#
# Writing videos: ParaView can only write mp4 itself on Windows. On Linux and macOS this
#   macro needs ffmpeg (on the PATH, or its location in FFMPEG below).

import collections
import os
import shutil
import subprocess
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import paraview
import paraview.simple
from paraview.simple import *
from vtkmodules.vtkCommonCore import vtkIdTypeArray, vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkCellTypes, vtkCompositeDataSet,
                                           vtkGenericCell, vtkPlane, vtkPolyData)
from vtkmodules.vtkFiltersCore import (vtkAppendPolyData, vtkCellDataToPointData,
                                       vtkClipPolyData, vtkPolyDataNormals, vtkTriangleFilter)
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray

# ------------------------------------------------------------- settings -------
# Names of the blocks. Capitals and extra spaces do not matter.
PARTS = {
    'Front wing':  'OSF: Front Wing - Output',
    'Rear wing':   'OSF: Rear Wing - Output',
    'Car body':    'OSF: Car - Output',
    'Front wheel': 'OSF: Wheels - Front Wheel - Output',
    'Rear wheel':  'OSF: Wheels - Rear Wheel - Output',
}
PRESSURE_ARRAY = 'pressure'        # array names. Capitals do not matter.
SHEAR_ARRAY = 'wall_shear_stress'
VELOCITY_ARRAY = 'velocity'

WHEELBASE = 1.53                   # front to rear axle, in meters
FRONT_AXLE = [0.0, 0.0, 0.0]       # on the ground, below the front axle
DENSITY = 1.225                    # kg/m^3
HALF_CAR = True                    # writes the values doubled as well as undoubled.
                                   # Set to False if both sides were simulated.

# Color range and colormap of each picture. High values are red in all of these.
SHEAR_COLORS = (0.0, 0.3), 'Turbo'
CP_COLORS = (-1.5, 0.5), 'Turbo'
CPT_COLORS = (-0.5, 1.0), 'Turbo'
VELOCITY_COLORS = (0.0, 25.0), 'Turbo'
PRESSURE_COLORS = (-300.0, 300.0), 'Cool to Warm'

FRAMES = 400                       # in each video, which plays 30 per second
AHEAD, BEHIND = 0.2, 1.0           # how far the slices reach past the car, in meters
SIDE, ABOVE = 0.4, 0.4
VIDEO_SIZE = (1920, 1080)          # largest width and height, which shrink to fit the
                                   # slice. (1280, 720) draws and writes faster.
IMAGE_SIZE = (2400, 1600)
FFMPEG = ''                        # '' = look for it on the PATH
# ------------------------------------------------------------------------------

FPS = 30

# The item in the Pipeline Browser. The macro hands it to ParaView as a plugin, which is
# what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import paraview
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain, smhint,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkTable

CHECKBOX = """
        <IntVectorProperty name="%s" label="%s" command="Set%s"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>"""
OUTPUTS = ['FrontWingImage', 'CarCpImages', 'CptAnimation', 'VelocityAnimation',
           'PressureAnimation']
LABELS = ['Front Wing Image', 'Car Cp Images', 'Cpt Animation', 'Velocity Animation',
          'Pressure Animation']
PANEL = ''.join(CHECKBOX % (name, label, name) for name, label in zip(OUTPUTS, LABELS)) + """
        <DoubleVectorProperty name="FreestreamSpeed" label="Freestream Speed"
                              command="SetFreestreamSpeed"
                              number_of_elements="1" default_values="0">
          <Documentation>In m/s. 0 reads it from the inlet.</Documentation>
        </DoubleVectorProperty>
        <StringVectorProperty name="OutputFolder" label="Output Folder"
                              command="SetOutputFolder" number_of_elements="1"/>
        <StringVectorProperty name="CaseName" command="SetCaseName"
                              number_of_elements="1" panel_visibility="never"/>
        <Property name="WriteResults" label="Write Results" command="WriteResults"
                  panel_widget="command_button"/>
        <Hints><OutputPort index="0" name="Text" type="text"/></Hints>"""


def setter(name):
    """A method that ParaView calls when a setting changes."""
    def change(self, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()
    return change


@smproxy.filter(name='AeroResults', label='Aero Results')
@smproperty.xml(PANEL)
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkCompositeDataSet'], composite_data_supported=True)
class AeroResults(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=1, outputType='vtkTable')
        self.image = self.cp = self.cpt = self.velocity = self.pressure = 0
        self.speed, self.folder, self.case = 0.0, '', ''

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    SetFrontWingImage, SetCarCpImages = setter('image'), setter('cp')
    SetCptAnimation = setter('cpt')
    SetVelocityAnimation, SetPressureAnimation = setter('velocity'), setter('pressure')
    SetFreestreamSpeed, SetOutputFolder = setter('speed'), setter('folder')
    SetCaseName = setter('case')

    def RequestData(self, request, inputs, outputs):
        shown = vtkStringArray()
        shown.SetName('Text')
        shown.InsertNextValue(paraview.aero_results.report(
            vtkDataObject.GetData(inputs[0], 0), self.speed, self.case))
        vtkTable.GetData(outputs, 0).AddColumn(shown)
        return 1

    def WriteResults(self):
        paraview.aero_results.write(self)           # defined in the macro
'''


# ---------------------------------------------------------- finding the data ---
def named_blocks(data, name=''):
    """Every block that has cells, with its name."""
    for count, get in (('GetNumberOfBlocks', 'GetBlock'),
                       ('GetNumberOfPartitionedDataSets', 'GetPartitionedDataSet'),
                       ('GetNumberOfPartitions', 'GetPartition'),
                       ('GetNumberOfPieces', 'GetPiece')):
        if data.IsA('vtkCompositeDataSet') and hasattr(data, count):
            found = []
            for i in range(getattr(data, count)()):
                child = getattr(data, get)(i)
                if child is not None:
                    own = (data.GetMetaData(i).Get(vtkCompositeDataSet.NAME())
                           if data.HasMetaData(i) else None)
                    found += named_blocks(child, own or name)
            return found
    return [(name, data)] if data.IsA('vtkDataSet') and data.GetNumberOfCells() else []


def dimension(block):
    """The highest cell dimension in a block: 3 for a volume, 2 for a surface."""
    types, cell, best = vtkCellTypes(), vtkGenericCell(), 0
    block.GetCellTypes(types)
    for i in range(types.GetNumberOfTypes()):
        cell.SetCellType(types.GetCellType(i))
        best = max(best, cell.GetCellDimension())
    return best


def split(data):
    """The surfaces of each part of the car, and the air."""
    blocks = named_blocks(data)

    def plain(name):
        return ' '.join(name.lower().split())

    parts = {part: [block for name, block in blocks if plain(name) == plain(wanted)]
             for part, wanted in PARTS.items()}
    missing = [PARTS[part] for part in parts if not parts[part]]
    if missing:
        raise RuntimeError('No block is called: %s. The blocks are: %s. Select the whole result, '
                           'or set PARTS at the top of the macro.'
                           % (', '.join(missing), ', '.join(name.strip() for name, _ in blocks)))
    return parts, [block for _, block in blocks if dimension(block) == 3]


def array_name(blocks, wanted, where):
    """The real name of an array, whatever its capitals. Every block must have it."""
    for block in blocks:
        names = [data.GetArrayName(i) or '' for data in (block.GetPointData(), block.GetCellData())
                 for i in range(data.GetNumberOfArrays())]
        match = [name for name in names if name.lower() == wanted.lower()]
        if not match:
            raise RuntimeError('There is no array "%s" in the %s. It has: %s. Set the names at '
                               'the top of the macro.' % (wanted, where, ', '.join(names)))
    return match[0]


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


def car_box(parts):
    return box([block for blocks in parts.values() for block in blocks])


def freestream(volumes, typed):
    """The speed the coefficients are based on, and where it came from."""
    if typed > 0:
        return typed, 'typed in'
    if not volumes:
        raise RuntimeError('The freestream speed is read from the air at the inlet, but the '
                           'selected data has no volume. Type it into Freestream Speed.')
    velocity = array_name(volumes, VELOCITY_ARRAY, 'volume')
    pressure = array_name(volumes, PRESSURE_ARRAY, 'volume')
    low, high = box(volumes)
    speeds, pressures = [], []
    for block in volumes:
        block = with_point_data(block, [velocity, pressure])
        x = vtk_to_numpy(block.GetPoints().GetData())[:, 0]
        at = np.flatnonzero(x < low[0] + 1e-4 * (high[0] - low[0]))
        arrays = [vtk_to_numpy(block.GetPointData().GetArray(name))[at]
                  for name in (velocity, pressure)]
        speeds.append(np.linalg.norm(arrays[0], axis=1))
        pressures.append(arrays[1])
    speed = float(np.median(np.concatenate(speeds)))
    if not speed > 0:
        raise RuntimeError('The air at the inlet is not moving. Type the speed into '
                           'Freestream Speed.')
    gauge = float(np.median(np.concatenate(pressures)))
    if abs(gauge) > 5 * 0.5 * DENSITY * speed ** 2:
        print('  WARNING: the inlet pressure is %.4g Pa. Cpt needs gauge pressure.' % gauge)
    return speed, 'read from the inlet'


# -------------------------------------------------------------- coefficients ---
def surface(block):
    """The block as triangles."""
    skin, triangles = vtkDataSetSurfaceFilter(), vtkTriangleFilter()
    skin.SetInputData(block)
    triangles.PassVertsOff()
    triangles.PassLinesOff()
    triangles.SetInputConnection(skin.GetOutputPort())
    triangles.Update()
    return triangles.GetOutput()


def on_corners(poly, name, tri):
    """Value at each triangle's three corners, from point data or cell data."""
    a = poly.GetPointData().GetArray(name)
    if a is not None:
        return vtk_to_numpy(a).astype(float)[tri]
    return np.stack([vtk_to_numpy(poly.GetCellData().GetArray(name)).astype(float)] * 3, axis=1)


def integrate(blocks, pressure, shear):
    """Total force, and moment about the front axle."""
    force, moment = np.zeros(3), np.zeros(3)
    for block in blocks:
        poly = surface(block)
        tri = ids(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        p, tau = on_corners(poly, pressure, tri), on_corners(poly, shear, tri)
        xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)[tri] - FRONT_AXLE
        area_vec = 0.5 * np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        area = np.linalg.norm(area_vec, axis=1)
        # A third of the triangle's force acts at the middle of each edge. This is
        # exact for the moment when pressure and shear vary linearly between corners.
        for i, j in ((0, 1), (1, 2), (2, 0)):
            f = (-0.5 * (p[:, i] + p[:, j])[:, None] * area_vec
                 + 0.5 * (tau[:, i] + tau[:, j]) * area[:, None]) / 3
            force += f.sum(axis=0)
            moment += np.cross(0.5 * (xyz[:, i] + xyz[:, j]), f).sum(axis=0)
    return force, moment


def report(data, typed_speed, case):
    """The text file."""
    parts, volumes = split(data)
    speed, origin = freestream(volumes, typed_speed)
    every = [block for blocks in parts.values() for block in blocks]
    names = [array_name(every, wanted, 'car surfaces')
             for wanted in (PRESSURE_ARRAY, SHEAR_ARRAY)]
    results = {part: integrate(blocks, *names) for part, blocks in parts.items()}
    simulated = sum(force for force, _ in results.values())

    dynamic = 0.5 * DENSITY * speed ** 2
    results['Total'] = simulated, sum(moment for _, moment in results.values())
    if simulated[2] < 0:
        rear = results['Total'][1][1] / WHEELBASE
        balance = '%.1f %% front' % (100 * (1 + rear / simulated[2]))
    else:
        balance = 'not defined, there is no net downforce'

    def table(title, copies):
        rows = [title,
                'ClA            %9.3f m^2' % (copies * simulated[2] / dynamic),
                'CdA            %9.3f m^2' % (copies * simulated[0] / dynamic),
                'Downforce      %9.1f N' % (-copies * simulated[2]),
                'Drag           %9.1f N' % (copies * simulated[0]),
                'Aero balance   ' + balance,
                '',
                '%-12s %9s %9s %13s %8s %14s' % ('PART', 'ClA [m^2]', 'CdA [m^2]',
                                                 'Downforce [N]', 'Drag [N]', 'Moment_y [N m]')]
        for part, (force, moment) in results.items():
            rows.append('%-12s %9.3f %9.3f %13.1f %8.1f %14.2f' % (
                part, copies * force[2] / dynamic, copies * force[0] / dynamic,
                -copies * force[2], copies * force[0], copies * moment[1]))
        return rows + ['']

    if HALF_CAR:
        tables = table('FULL CAR (doubled)', 2) + table('HALF CAR (as simulated)', 1)
    else:
        tables = table('FULL CAR', 1)
    return '\n'.join([
        'Aero results: ' + case,
        '',
        'Freestream speed   %.4g m/s (%s)' % (speed, origin),
        'Air density        %.4g kg/m^3' % DENSITY,
        'Wheelbase          %.4g m' % WHEELBASE,
        '',
        *tables,
        'Negative ClA is downforce. Moment_y is about the ground below the front axle,',
        'and positive is nose up.',
        ''])


# ---------------------------------------------------------- slicing the air ---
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
        """Triangles where the plane meets the cells: corners, values and connections.
        Value has one column for each variable."""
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
                values.append(value[a] + t[:, None] * (value[b] - value[a]))
            n = np.arange(count, count + len(use))
            m = len(use)
            for i, j, k in ((0, 1, 2),) if lone else ((0, 1, 2), (0, 2, 3)):
                triangles.append(np.stack([n + i * m, n + j * m, n + k * m], axis=1))
            count += len(edges) * m
        points = np.concatenate(points)
        points[:, axis] = position
        return points, np.concatenate(values), np.concatenate(triangles)


class Air:
    """The air around the car, ready to be cut into slices along X."""

    def __init__(self, parts, volumes, compute):
        if not volumes:
            raise RuntimeError('The animations need the air, but the selected data has only '
                               'surfaces.')
        wanted = [array_name(volumes, name, 'volume') for name in (VELOCITY_ARRAY, PRESSURE_ARRAY)]
        low, high = box(volumes)
        car_low, car_high = car_box(parts)
        print('Car found: X %.3f to %.3f, Y %.3f to %.3f, Z %.3f to %.3f'
              % tuple(np.transpose([car_low, car_high]).ravel()))
        if not 0.5 < car_high[0] - car_low[0] < 10:
            print('  WARNING: the car is %.4g long. The distances around it are in meters, so '
                  'check the units.' % (car_high[0] - car_low[0]))
        self.low = np.maximum(low, [car_low[0] - AHEAD, car_low[1] - SIDE, low[2]])
        self.high = np.minimum(high, car_high + [BEHIND, SIDE, ABOVE])
        self.pieces = []
        for block in volumes:
            piece = crop(block, self.low, self.high, wanted)
            if piece is not None:
                piece.sort(0)
                # One column for each variable
                self.pieces.append((piece, compute(*(piece.arrays.pop(n) for n in wanted))))

    def positions(self, count):
        """Front to rear, just inside the edges so there is air to cut."""
        edge = 1e-3 * (self.high[0] - self.low[0])
        return np.linspace(self.low[0] + edge, self.high[0] - edge, count)

    def cut(self, x):
        """The slice of each piece, and for each corner which edges it lies beyond."""
        low, high = self.low.copy(), self.high.copy()
        low[0], high[0] = -np.inf, np.inf           # rounding must not drop the slice
        cuts = [piece.cut(0, x, values) for piece, values in self.pieces]
        return [(*cut, sides(cut[0], low, high)) for cut in cuts]

    def slices(self, positions):
        """Yields the slices in order. The next few are cut while one is being drawn."""
        with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 1))) as workers:
            waiting, later = collections.deque(), iter(positions)
            for _ in positions:
                while len(waiting) < 5 and (x := next(later, None)) is not None:
                    waiting.append(workers.submit(self.cut, x))
                joined = vtkAppendPolyData()
                for cut in waiting.popleft().result():
                    for part in self.trim(*cut):
                        joined.AddInputData(part)
                joined.Update()
                yield joined.GetOutput()

    def trim(self, points, values, tri, code):
        """Polygons of one slice, cut off at the edges of the region."""
        a, b, c = code[tri[:, 0]], code[tri[:, 1]], code[tri[:, 2]]
        inside, crossing = (a | b | c) == 0, ((a | b | c) != 0) & ((a & b & c) == 0)
        whole = vtkPoints()
        whole.SetData(numpy_to_vtk(points, deep=1))
        for group in (inside, crossing):
            if not group.any():
                continue
            part, cells = vtkPolyData(), vtkCellArray()
            cells.SetData(3, numpy_to_vtkIdTypeArray(tri[group].astype(np.int64).ravel(),
                                                     deep=1))
            part.SetPoints(whole)
            part.SetPolys(cells)
            for i in range(values.shape[1]):
                column = numpy_to_vtk(np.ascontiguousarray(values[:, i], np.float32), deep=1)
                column.SetName('Aero slice %d' % i)
                part.GetPointData().AddArray(column)
            if group is crossing:
                for axis in (1, 2):
                    for edge, sign in ((self.low, 1.0), (self.high, -1.0)):
                        plane, clip = vtkPlane(), vtkClipPolyData()
                        origin, normal = [0.0] * 3, [0.0] * 3
                        origin[axis], normal[axis] = edge[axis], sign
                        plane.SetOrigin(origin)
                        plane.SetNormal(normal)
                        clip.SetInputData(part)
                        clip.SetClipFunction(plane)
                        # Without this it clips on the active scalars' values
                        clip.GenerateClipScalarsOff()
                        clip.Update()
                        part = clip.GetOutput()
            yield part


# ------------------------------------------------------------------- drawing ---
class Canvas:
    """A view of its own to draw in, which is gone afterwards."""

    def __init__(self, size):
        self.size, self.made = size, []

    def __enter__(self):
        self.before = GetActiveView(), GetActiveSource()
        self.layout = CreateLayout(name='Aero results')
        self.view = view = CreateView('RenderView')
        if GetLayout(view) is not None:
            GetLayout(view).RemoveView(view)
        self.layout.AssignView(0, view)
        # Draw in the background at the size of the picture, whatever size the view has
        self.window = view.SMProxy.GetRenderWindow()
        self.window.SetUseOffScreenBuffers(True)
        view.ViewSize = self.size
        view.OrientationAxesVisibility = 0
        view.CameraParallelProjection = 1
        return self

    def __exit__(self, *_):
        self.window.SetUseOffScreenBuffers(False)
        for item in reversed(self.made):
            Delete(item)
        Delete(self.view)
        RemoveLayout(self.layout)
        view, source = self.before
        if view is not None:
            SetActiveView(view)
        SetActiveSource(source)

    def add(self, source):
        self.made.append(source)
        return source

    def data(self, data):
        """Puts data in the pipeline, so that it can be drawn."""
        source = self.add(paraview.simple.PVTrivialProducer(registrationName='Aero drawing'))
        self.replace(source, data)
        return source

    def replace(self, source, data):
        source.GetClientSideObject().SetOutput(data)
        source.SMProxy.MarkModified(source.SMProxy)
        source.UpdatePipeline()

    def colors(self, array, title, limits, colormap):
        """A colormap and its legend, which starts hidden."""
        colors = self.add(GetColorTransferFunction(array))
        colors.AutomaticRescaleRangeMode = 'Never'
        apply_colormap(colors, colormap)
        colors.RescaleTransferFunction(*limits)
        legend = GetScalarBar(colors, self.view)
        legend.Title, legend.ComponentTitle = title, ''
        legend.WindowLocation = 'Any Location'
        legend.Orientation = 'Horizontal'
        legend.Position = [0.25, 0.02]
        legend.ScalarBarLength = 0.5
        legend.HorizontalTitle = 1
        # Newer versions write number formats as {:.3g} instead of %.3g
        legend.RangeLabelFormat = '{:.3g}' if '{' in legend.RangeLabelFormat else '%.3g'
        legend.Visibility = 0
        return colors, legend

    def label(self):
        label = self.add(Text(registrationName='Aero label'))
        words = Show(label, self.view)
        words.WindowLocation = 'Upper Center'
        words.FontSize = 18
        return label

    def look(self, middle, direction, up, scale):
        """Aims the camera. Scale is half the height of the picture in meters."""
        self.view.CameraFocalPoint = list(middle)
        self.view.CameraPosition = [m + 10 * d for m, d in zip(middle, direction)]
        self.view.CameraViewUp = list(up)
        self.view.CameraParallelScale = scale

    def save(self, name, low, high, eye, up):
        """Saves an image of the box from low to high, seen from the direction of eye."""
        eye = np.array(eye, float) / np.linalg.norm(eye)
        across = np.cross(up, eye)
        across /= np.linalg.norm(across)
        up = np.cross(eye, across)
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                            for z in (low[2], high[2])])
        width, height = (np.ptp(corners @ axis) for axis in (across, up))
        half = 0.5 * max(height / 0.78, width / 0.94 * IMAGE_SIZE[1] / IMAGE_SIZE[0])
        self.look((low + high) / 2 - 0.07 * half * up, eye, up, half)
        self.picture()                              # the first LIC picture can be coarse
        SaveScreenshot(name, self.view, ImageResolution=IMAGE_SIZE)
        print('Saved ' + name)

    def picture(self):
        return self.view.SMProxy.CaptureWindow(1)   # this also renders


def apply_colormap(colors, name):
    """Apply a preset. Some have a longer name in ParaView 5."""
    presets = paraview.servermanager.vtkSMTransferFunctionPresets
    presets = presets.GetInstance() if hasattr(presets, 'GetInstance') else presets()
    if not presets.HasPreset(name):
        name += ' (matplotlib)'
    colors.ApplyPreset(name, True)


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


def video_layout(across, up):
    """Image size, and pixels per meter, for a slice with room for the text and legend."""
    top, bottom, side = 70, 130, 40
    width, height = VIDEO_SIZE
    scale = min((width - 2 * side) / across, (height - top - bottom) / up)
    width = min(width, max(int(across * scale) + 2 * side, 900))
    height = min(height, int(up * scale) + top + bottom)
    # Video formats need even sizes
    return (width // 4 * 4, height // 4 * 4), scale, (bottom - top) / 2 / scale


def draw_animations(parts, volumes, speed, wanted, path):
    """Sweeps once and draws every wanted variable from the same slices."""
    began = time.time()
    dynamic = 0.5 * DENSITY * speed ** 2

    def compute(velocity, pressure):
        squared = np.einsum('ij,ij->i', velocity, velocity)
        fields = {'Cpt': lambda: (pressure + 0.5 * DENSITY * squared) / dynamic,
                  'Velocity': lambda: np.sqrt(squared),
                  'Pressure': lambda: pressure}
        return np.stack([fields[name]() for name in wanted], axis=1).astype(np.float32)

    looks = {'Cpt': ('Cpt', *CPT_COLORS), 'Pressure': ('Pressure (Pa)', *PRESSURE_COLORS),
             'Velocity': ('Velocity magnitude (m/s)', *VELOCITY_COLORS)}
    air = Air(parts, volumes, compute)
    size = air.high - air.low
    pixels, scale, shift = video_layout(size[1], size[2])
    middle = (air.low + air.high) / 2 - [0, 0, shift]
    final = [path(name + '.mp4') for name in wanted]
    unfinished = [name[:-4] + '_unfinished.mp4' for name in final]
    writers = [make_writer(name) for name in unfinished]
    done = False
    try:
        with Canvas(pixels) as canvas:
            canvas.look(middle, (1, 0, 0), (0, 0, 1), pixels[1] / 2 / scale)
            canvas.view.InteractionMode = '2D'
            label, source = canvas.label(), None
            colors = [canvas.colors('Aero slice %d' % i, *looks[name])
                      for i, name in enumerate(wanted)]
            positions = air.positions(FRAMES)
            for x, piece in zip(positions, air.slices(positions)):
                if source is None:
                    source = canvas.data(piece)
                    shown = Show(source, canvas.view)
                    shown.Representation = 'Surface'
                    shown.Ambient, shown.Diffuse, shown.Specular = 1.0, 0.0, 0.0
                else:
                    canvas.replace(source, piece)
                label.Text = 'X = %.3f m' % x
                for i, writer in enumerate(writers):
                    shown.ColorArrayName = ['POINTS', 'Aero slice %d' % i]
                    shown.LookupTable = colors[i][0]
                    for j, (_, legend) in enumerate(colors):
                        legend.Visibility = int(i == j)
                    writer.add(canvas.picture())
        for writer in writers:
            writer.close()
        done = True
    finally:
        if not done:
            for writer in writers:
                try:
                    writer.close()
                except Exception:
                    pass                    # the first error is the one to report
            for name in unfinished:
                if os.path.exists(name):
                    os.remove(name)
    for name, target in zip(unfinished, final):
        os.replace(name, target)
        print('Saved ' + target)
    print('  %d frames each, in %.0f s.' % (FRAMES, time.time() - began))


def draw_front_wing(parts, path):
    """Wall shear stress with LIC lines, from above and from below."""
    blocks = parts['Front wing']
    shear = array_name(blocks, SHEAR_ARRAY, 'front wing')
    joined = vtkAppendPolyData()
    for block in blocks:
        joined.AddInputData(with_point_data(surface(block), [shear]))
    joined.Update()
    wing = vtkPolyData()
    wing.CopyStructure(joined.GetOutput())
    vectors = vtk_to_numpy(joined.GetOutput().GetPointData().GetArray(shear))
    for name, values in (('Aero shear vector', vectors),
                         ('Aero shear', np.linalg.norm(vectors, axis=1))):
        array = numpy_to_vtk(np.ascontiguousarray(values, np.float32), deep=1)
        array.SetName(name)
        wing.GetPointData().AddArray(array)
    low, high = np.reshape(wing.GetBounds(), (3, 2)).T
    with Canvas([n // 2 for n in IMAGE_SIZE]) as canvas:
        shown = Show(canvas.data(wing), canvas.view)
        if 'Surface LIC' not in shown.GetProperty('Representation').Available:
            raise RuntimeError('The front wing image needs Surface LIC. Load that plugin under '
                               'Tools > Manage Plugins, then try again.')
        shown.Representation = 'Surface LIC'
        shown.SelectInputVectors = ['POINTS', 'Aero shear vector']
        colors, legend = canvas.colors('Aero shear', 'Wall shear stress (Pa)', *SHEAR_COLORS)
        shown.ColorArrayName, shown.LookupTable = ['POINTS', 'Aero shear'], colors
        legend.Visibility = 1
        # Lines darken the colors without washing them out, and no shading is added,
        # so the colors can be read against the legend
        shown.ColorMode, shown.MapModeBias = 'Multiply', 0.35
        shown.Ambient, shown.Diffuse, shown.Specular = 1.0, 0.0, 0.0
        label = canvas.label()
        for side, height in (('above', 1.0), ('below', -1.0)):
            # From slightly ahead of the wing and a little outboard
            eye = [-0.35, 0.05 * np.sign(low[1] + high[1]), height]
            label.Text = 'Front wing from ' + side
            canvas.save(path('front_wing_shear_%s.png' % side), low, high, eye, (0, 0, 1))


def draw_car(parts, speed, path):
    """Cp on the whole car, from five sides. A half car is mirrored."""
    blocks = [block for blocks in parts.values() for block in blocks]
    pressure = array_name(blocks, PRESSURE_ARRAY, 'car surfaces')
    joined, normals = vtkAppendPolyData(), vtkPolyDataNormals()
    for block in blocks:
        poly = with_point_data(surface(block), [pressure])
        xyz = vtk_to_numpy(poly.GetPoints().GetData())
        cp = vtk_to_numpy(poly.GetPointData().GetArray(pressure)) / (0.5 * DENSITY * speed ** 2)
        for side in (1, -1) if HALF_CAR else (1,):
            points, copy = vtkPoints(), vtkPolyData()
            points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz * [1, side, 1], np.float32),
                                        deep=1))
            copy.SetPoints(points)
            copy.SetPolys(poly.GetPolys())
            array = numpy_to_vtk(np.ascontiguousarray(cp, np.float32), deep=1)
            array.SetName('Aero Cp')
            copy.GetPointData().AddArray(array)
            joined.AddInputData(copy)
    # Smooth shading that keeps the sharp edges
    normals.SetInputConnection(joined.GetOutputPort())
    normals.ConsistencyOff()
    normals.Update()
    car = normals.GetOutput()
    low, high = np.reshape(car.GetBounds(), (3, 2)).T
    with Canvas([n // 2 for n in IMAGE_SIZE]) as canvas:
        shown = Show(canvas.data(car), canvas.view)
        shown.Representation = 'Surface'
        # Some shading shows the car's shape. It darkens surfaces seen at an angle.
        shown.Ambient, shown.Diffuse, shown.Specular = 0.6, 0.4, 0.0
        colors, legend = canvas.colors('Aero Cp', 'Cp', *CP_COLORS)
        shown.ColorArrayName, shown.LookupTable = ['POINTS', 'Aero Cp'], colors
        # The automatic numbers crowd the ends of this range
        legend.UseCustomLabels = 1
        legend.CustomLabels = list(np.linspace(*CP_COLORS[0], 5)[1:-1])
        legend.Visibility = 1
        label = canvas.label()
        # The nose is on the left from the side, from above and from below
        for side, eye, up in (('front', (-1, 0, 0), (0, 0, 1)), ('back', (1, 0, 0), (0, 0, 1)),
                              ('top', (0, 0, 1), (0, 1, 0)), ('bottom', (0, 0, -1), (0, -1, 0)),
                              ('side', (0, -1, 0), (0, 0, 1))):
            label.Text = 'Cp, ' + side
            canvas.save(path('car_Cp_%s.png' % side), low, high, eye, up)


# --------------------------------------------------------------------- macro ---
def write(settings):
    """Writes the text file and whatever is ticked in the panel."""
    data = settings.GetInputDataObject(0, 0)
    text = report(data, settings.speed, settings.case)
    os.makedirs(settings.folder, exist_ok=True)

    def path(name):
        return os.path.join(settings.folder, settings.case + '_' + name)

    with open(path('forces.txt'), 'w') as f:
        f.write(text)
    print('Saved ' + path('forces.txt'))
    parts, volumes = split(data)
    if settings.image:
        draw_front_wing(parts, path)
    if settings.cp:
        draw_car(parts, freestream(volumes, settings.speed)[0], path)
    wanted = [name for name, ticked in (('Cpt', settings.cpt), ('Velocity', settings.velocity),
                                        ('Pressure', settings.pressure)) if ticked]
    if wanted:
        draw_animations(parts, volumes, freestream(volumes, settings.speed)[0], wanted, path)
    print('Done.')


def load_filter():
    # The filter finds these here, so editing this file takes effect without
    # restarting ParaView
    paraview.aero_results = types.SimpleNamespace(report=report, write=write)
    if not hasattr(paraview.simple, 'AeroResults'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'aero_results_filter.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def pick_result():
    """The file that the selected item comes from, or the only file open."""
    def file_name(proxy):
        for name in ('CaseFileName', 'FileName'):
            if proxy.SMProxy.GetProperty(name):
                value = proxy.GetPropertyValue(name)
                return value if isinstance(value, str) else value[0]
        return ''

    source = GetActiveSource()
    while source is not None and source.SMProxy.GetProperty('Input'):
        source = source.Input
        source = source[0] if isinstance(source, (list, tuple)) else source
        source = getattr(source, 'SourceProxy', source)
    if source is None or not file_name(source):
        files = [s for s in GetSources().values() if file_name(s)]
        if len(files) != 1:
            raise RuntimeError('Click the result in the Pipeline Browser, then run this macro '
                               'again.')
        source = files[0]
    return source, file_name(source)


def main():
    result, file = pick_result()
    load_filter()
    # Results with several steps open on the first one. Only the last is the final answer.
    steps = GetTimeKeeper().TimestepValues
    if hasattr(steps, '__len__') and len(steps) > 1:
        GetAnimationScene().GoToLast()
        print('The file holds %d time steps. Using the last one.' % len(steps))
    settings = paraview.simple.AeroResults(registrationName='Aero results', Input=result)
    if not settings.SMProxy.GetProperty('CarCpImages'):
        Delete(settings)
        raise RuntimeError('ParaView is still using an older version of this macro. Restart '
                           'ParaView, then run it again.')
    settings.OutputFolder = os.path.join(os.path.dirname(os.path.abspath(file)), 'aero_results')
    settings.CaseName = os.path.splitext(os.path.basename(file))[0]
    settings.UpdatePipeline()
    SetActiveSource(settings)              # so its settings are on screen
    if settings.GetDataInformation().GetNumberOfRows() == 0:
        raise RuntimeError('No coefficients were computed. See the message above.')
    settings.SMProxy.InvokeCommand('WriteResults')

    view = GetActiveViewOrCreate('RenderView')
    text = Show(settings, view)
    text.WindowLocation = 'Upper Left Corner'
    text.Justification = 'Left'
    text.FontFamily = 'Courier'            # keeps the columns straight
    text.FontSize = 12
    Render(view)


main()
