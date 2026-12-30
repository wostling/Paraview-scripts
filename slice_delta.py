# ParaView macro: difference between two runs on a slice plane you can drag
#
# How to use
#   1. Open both runs. The volume results are needed (velocity and pressure in the
#      air), not only the car surfaces. Click Apply on both.
#   2. In the Pipeline Browser, select both runs (Ctrl+click) and run this macro.
#      The one opened first is the baseline. If exactly two files are open, you do
#      not need to select anything.
#   3. Click "Slice delta" in the Pipeline Browser. The plane works like the one in
#      ParaView's Slice filter: drag it or its arrow in the 3D view, type an Origin
#      and Normal, or use the X/Y/Z Normal buttons. Then click Apply.
#      Turn on Auto Apply (toolbar) to update each time you let go of the plane.
#      Other settings in the same panel:
#        Quantity      what to subtract. "Other array" offers any array in the files.
#        Swap Runs     subtract the other way round
#        Region        only around the car, or the whole domain
#        Margin        how far past the car the region goes, in mesh units
#        Resolution    sample points along the longer side of the slice
#        Freestream Speed   for Cp and Cpt. 0 reads it from each run's inlet.
#        Density       for Cp and Cpt
#        Colormap, Custom Color Range   set a range to compare several slices.
#                      Otherwise the colors rescale for each slice.
#
#   The plot shows new minus baseline at the same point in space. Points inside
#   either car are blank. Outlines show both cars where the plane cuts them.
#   The arrays "Baseline" and "New" on the slice hold each run's own values.
#   Messages are printed to View > Output Messages (or the Python Shell).
#   Before loading a saved state file that uses this plot, run this macro once so
#   that ParaView knows the filter. An error about selecting two runs is fine then.
#   In a loaded state the legend and Colormap menu do not follow your changes.
#
# Axes: +X rearward, +Z up, +Y to the driver's right. Both runs must use the same
# origin and units.
#
# Method
#   Each run's volume is cut by the plane, and both cuts are interpolated linearly
#   onto one regular grid, so the meshes do not have to match.
#   Cp  = p / (0.5 rho Vinf^2)       Cpt = (p + 0.5 rho V^2) / (0.5 rho Vinf^2)
#   Vorticity and Q-criterion come from the 3D velocity gradients of the volume cells
#   around the plane, not from the flat slice.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------- settings for new plots ---
PRESSURE = 'pressure'              # scalar, gauge pressure
VELOCITY = 'velocity'              # vector

QUANTITY = 'Total pressure (Cpt)'  # one of the names in QUANTITIES below
FREESTREAM_SPEED = 0.0             # m/s, 0 = read it from each run's inlet
DENSITY = 1.225                    # kg/m3
COLORMAP = 'Cool to Warm'          # one of the names in COLORMAPS below

FLOW_X = 1                         # +1: air flows toward +X (nose points to -X)
                                   # -1: air flows toward -X (nose points to +X)
# ------------------------------------------------------------------------------

# Same order as the menus in the filter: name, legend text
QUANTITIES = [('Total pressure (Cpt)', 'Cpt'),
              ('Static pressure (Cp)', 'Cp'),
              ('Speed', 'speed [m/s]'),
              ('Velocity X', 'velocity X [m/s]'),
              ('Velocity Y', 'velocity Y [m/s]'),
              ('Velocity Z', 'velocity Z [m/s]'),
              ('Vorticity X', 'vorticity X [1/s]'),
              ('Vorticity Y', 'vorticity Y [1/s]'),
              ('Vorticity Z', 'vorticity Z [1/s]'),
              ('Vorticity magnitude', 'vorticity magnitude [1/s]'),
              ('Q-criterion', 'Q-criterion [1/s\u00b2]'),
              ('Other array', None)]
COLORMAPS = ['Cool to Warm', 'Viridis', 'Plasma', 'Turbo', 'Jet', 'Rainbow Uniform',
             'Black-Body Radiation', 'Grayscale']
NEW_COLOR, BASE_COLOR = [0.0, 0.0, 0.0], [0.0, 0.6, 0.25]

# The filter behind the plot. The macro hands it to ParaView as a plugin, which is
# what puts its settings and the plane in the Properties panel.
FILTER_PLUGIN = r'''
import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkCellTypes, vtkDataObject,
                                           vtkGenericCell, vtkPlane, vtkPolyData,
                                           vtkUnstructuredGrid)
from vtkmodules.vtkFiltersCore import (vtkAppendFilter, vtkAppendPolyData,
                                       vtkCellDataToPointData, vtkCleanPolyData,
                                       vtkFeatureEdges, vtkPlaneCutter, vtkTriangleFilter)
from vtkmodules.vtkFiltersGeneral import vtkGradientFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray
try:
    from vtkmodules.vtkFiltersCore import vtkExtractCells
except ImportError:                    # where older versions keep it
    from vtkmodules.vtkFiltersExtraction import vtkExtractCells

CPT, CP, SPEED, VX, VY, VZ, WX, WY, WZ, WMAG, Q, OTHER = range(12)
VORTICITY, Q_CRITERION = 'slice_delta_vorticity', 'slice_delta_q'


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


def values(point_data, name):
    return vtk_to_numpy(point_data.GetArray(name)).astype(float)


def new_cutter(grid):
    cutter = vtkPlaneCutter()
    cutter.SetInputData(grid)
    cutter.SetPlane(vtkPlane())
    cutter.ComputeNormalsOff()
    cutter.GeneratePolygonsOff()
    return cutter


def triangles_only(poly):
    if poly.GetPolys().GetMaxCellSize() <= 3:
        return poly
    convert = vtkTriangleFilter()
    convert.SetInputData(poly)
    convert.Update()
    return convert.GetOutput()


class Run:
    """One simulation. Keeps what is slow to compute, so moving the plane is quick."""

    def __init__(self, data, label):
        self.label = label
        self.volumes, surfaces = [], []
        for block in leaves(data):
            if block is None or not block.IsA('vtkDataSet') or not block.GetNumberOfCells():
                continue
            kind = dimension(block)
            if kind == 3:
                self.volumes.append(block)
            elif kind == 2:
                surfaces.append(block)
        if not self.volumes:
            raise RuntimeError(
                'The %s run has no volume cells, only surfaces. A slice through the air '
                'needs the volume results. Include the fluid volume in the export, or '
                'in your Extract Block.' % label)
        self.low, self.high = box(self.volumes)
        self.car_blocks = [s for s in surfaces if self.on_car(s)]
        self.car = None
        self.grids, self.cutters, self.near = {}, {}, {}
        self.inlet = None

    def on_car(self, block):
        """Leaves out the tunnel walls, inlet, outlet, symmetry plane and ground."""
        low, high = box([block])
        size, near = self.high - self.low, 1e-4 * (self.high - self.low)
        flat_ground = high[2] - self.low[2] < near[2]
        return not (high[0] - low[0] > 0.8 * size[0] or flat_ground
                    or low[0] < self.low[0] + near[0] or high[0] > self.high[0] - near[0]
                    or high[2] > self.high[2] - near[2])

    def find(self, name):
        """The array called name, whatever its capitals, in every volume block."""
        available = set()
        for i, block in enumerate(self.volumes):
            for data in (block.GetPointData(), block.GetCellData()):
                for k in range(data.GetNumberOfArrays()):
                    if data.GetArrayName(k):
                        available.add(data.GetArrayName(k))
        for candidate in sorted(available, key=lambda a: a != name):
            if candidate.lower() == name.lower():
                return candidate
        raise RuntimeError('The %s run has no array "%s" in its volume. It has: %s.'
                           % (self.label, name, ', '.join(sorted(available)) or 'none'))

    def grid(self, i, name):
        """Volume block i as an unstructured grid with one point array from the file."""
        if (i, name) in self.grids:
            return self.grids[i, name]
        block = self.volumes[i]
        if not block.IsA('vtkUnstructuredGrid'):
            convert = vtkAppendFilter()
            convert.AddInputData(block)
            convert.Update()
            block = convert.GetOutput()
        bare = vtkUnstructuredGrid()
        bare.CopyStructure(block)
        array = block.GetPointData().GetArray(name)
        if array is None:
            array = block.GetCellData().GetArray(name)
            if array is None:
                return None
            bare.GetCellData().AddArray(array)
            convert = vtkCellDataToPointData()
            convert.SetInputData(bare)
            convert.Update()
            array = convert.GetOutput().GetPointData().GetArray(name)
            bare.GetCellData().Initialize()
        bare.GetPointData().AddArray(array)
        self.grids[i, name] = bare
        return bare

    def gradients(self, i, velocity, origin, normal):
        """Vorticity and Q in volume block i, only for the cells near the plane.

        A point's gradient is the average over the cells around it. Keeping every cell
        that shares a point with a cut cell gives the same answer as the full volume.
        """
        plane = (velocity, tuple(origin), tuple(normal))
        if self.near.get(i, (None,))[0] == plane:
            return self.near[i][1]
        grid = self.grid(i, velocity)
        if grid is None:
            return None
        cells = grid.GetCells()
        ids = vtk_to_numpy(cells.GetConnectivityArray())
        first = vtk_to_numpy(cells.GetOffsetsArray())[:-1]
        side = vtk_to_numpy(grid.GetPoints().GetData()) @ normal - origin @ normal
        corner = side[ids]
        crossed = ((np.minimum.reduceat(corner, first) <= 0)
                   & (np.maximum.reduceat(corner, first) >= 0))
        marked = np.zeros(len(side), bool)
        size = np.diff(vtk_to_numpy(cells.GetOffsetsArray()))
        marked[ids[np.repeat(crossed, size)]] = True
        keep = np.flatnonzero(np.logical_or.reduceat(marked[ids], first))
        extract = vtkExtractCells()
        extract.SetInputData(grid)
        extract.SetCellIds(keep.astype(np.int64), len(keep))
        gradient = vtkGradientFilter()
        gradient.SetInputConnection(extract.GetOutputPort())
        gradient.SetInputArrayToProcess(0, 0, 0, vtkDataObject.FIELD_ASSOCIATION_POINTS,
                                        velocity)
        gradient.ComputeGradientOff()
        gradient.ComputeVorticityOn()
        gradient.ComputeQCriterionOn()
        gradient.SetVorticityArrayName(VORTICITY)
        gradient.SetQCriterionArrayName(Q_CRITERION)
        gradient.Update()
        self.near[i] = plane, gradient.GetOutput()
        return self.near[i][1]

    def cutter(self, i, names):
        """Cuts volume block i. Kept, so its search tree is built only once."""
        key = i, tuple(names)
        if key not in self.cutters:
            grids = [self.grid(i, name) for name in names]
            if any(g is None for g in grids):
                self.cutters[key] = None
            else:
                joined = vtkUnstructuredGrid()
                joined.CopyStructure(grids[0])
                for g, name in zip(grids, names):
                    joined.GetPointData().AddArray(g.GetPointData().GetArray(name))
                self.cutters[key] = new_cutter(joined)
        return self.cutters[key]

    def cut(self, names, origin, normal):
        """Triangles where the plane meets the volume, with the named point arrays."""
        found, missing = [], 0
        for i in range(len(self.volumes)):
            if names[0].startswith((VORTICITY, Q_CRITERION)):
                near = self.gradients(i, names[0].split('|')[1], origin, normal)
                cutter = new_cutter(near) if near is not None else None
            else:
                cutter = self.cutter(i, names)
            if cutter is None:
                missing += 1
                continue
            cutter.GetPlane().SetOrigin(origin)
            cutter.GetPlane().SetNormal(normal)
            cutter.Update()
            for piece in leaves(cutter.GetOutputDataObject(0)):
                if piece is not None and piece.GetNumberOfPolys():
                    found.append(triangles_only(piece))
        if missing:
            print('  WARNING: %d volume block(s) of the %s run lack %s and were skipped.'
                  % (missing, self.label, ' or '.join(n.split('|')[-1] for n in names)))
        return found

    def speed_at_inlet(self, velocity, flow_x):
        """Median speed on the upstream end of the domain."""
        if self.inlet is None:
            end = self.low[0] if flow_x > 0 else self.high[0]
            near = 1e-4 * (self.high[0] - self.low[0])
            speeds = []
            for i, block in enumerate(self.volumes):
                b = block.GetBounds()
                if min(abs(b[0] - end), abs(b[1] - end)) > near:
                    continue
                grid = self.grid(i, velocity)
                if grid is not None:
                    x = vtk_to_numpy(grid.GetPoints().GetData())[:, 0]
                    v = vtk_to_numpy(grid.GetPointData().GetArray(velocity))[abs(x - end) < near]
                    speeds.append(np.linalg.norm(v.astype(float), axis=1))
            self.inlet = float(np.median(np.concatenate(speeds))) if speeds else 0.0
        if not self.inlet > 1e-3:
            raise RuntimeError('Could not read the freestream speed of the %s run from its '
                               'inlet. Type it into Freestream Speed.' % self.label)
        return self.inlet

    def surface(self):
        if self.car is None:
            joined = vtkAppendPolyData()
            for block in self.car_blocks:
                skin = vtkDataSetSurfaceFilter()
                skin.SetInputData(block)
                skin.Update()
                bare = vtkPolyData()
                bare.CopyStructure(skin.GetOutput())
                joined.AddInputData(bare)
            if self.car_blocks:
                joined.Update()
            self.car = joined.GetOutput() if self.car_blocks else vtkPolyData()
        return self.car


def plane_axes(normal):
    """Directions across and up the slice. Up is as close to +Z as it can be."""
    up = np.array([0.0, 0.0, 1.0])
    if abs(normal[2]) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    up = up - normal * (up @ normal)
    up /= np.linalg.norm(up)
    across = np.cross(up, normal)
    if across[np.argmax(np.abs(across))] < 0:
        across = -across
    return across, up


def sample(pieces, names, start, spacing, shape, origin, across, up):
    """Linear interpolation from the cut triangles onto the grid. NaN = no air there."""
    nu, nv = shape
    out = {}
    for piece in pieces:
        tri = vtk_to_numpy(piece.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        xyz = vtk_to_numpy(piece.GetPoints().GetData()).astype(float) - origin
        u, v = (xyz @ across - start[0]) / spacing, (xyz @ up - start[1]) / spacing
        tu, tv = u[tri], v[tri]
        slack = 1e-6
        i0 = np.maximum(np.ceil(tu.min(axis=1) - slack), 0).astype(np.int64)
        i1 = np.minimum(np.floor(tu.max(axis=1) + slack), nu - 1).astype(np.int64)
        j0 = np.maximum(np.ceil(tv.min(axis=1) - slack), 0).astype(np.int64)
        j1 = np.minimum(np.floor(tv.max(axis=1) + slack), nv - 1).astype(np.int64)
        ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
        area = ((tu[:, 1] - tu[:, 0]) * (tv[:, 2] - tv[:, 0])
                - (tu[:, 2] - tu[:, 0]) * (tv[:, 1] - tv[:, 0]))
        use = np.flatnonzero((ni * nj > 0) & (area != 0))
        if not len(use):
            continue
        data = {name: values(piece.GetPointData(), name) for name in names}
        ends = np.cumsum((ni * nj)[use])
        # In batches, to keep the memory use down
        for batch in np.split(use, np.searchsorted(ends, np.arange(4e6, ends[-1], 4e6))):
            count = (ni * nj)[batch]
            t = np.repeat(batch, count)
            k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            i, j = i0[t] + k // nj[t], j0[t] + k % nj[t]
            a, b, c = tri[t].T
            wb = ((i - u[a]) * (v[c] - v[a]) - (u[c] - u[a]) * (j - v[a])) / area[t]
            wc = ((u[b] - u[a]) * (j - v[a]) - (i - u[a]) * (v[b] - v[a])) / area[t]
            wa = 1 - wb - wc
            # The slack is a distance in grid steps, so slivers do not reach further
            reach = slack * (1 + np.abs(tu[t] - tu[t][:, :1]).max(axis=1)
                             + np.abs(tv[t] - tv[t][:, :1]).max(axis=1)) / np.abs(area[t])
            inside = np.minimum(np.minimum(wa, wb), wc) >= -np.minimum(reach, 1e-2)
            where = (i * nv + j)[inside]
            wa, wb, wc = wa[inside], wb[inside], wc[inside]
            a, b, c = a[inside], b[inside], c[inside]
            for name, d in data.items():
                d = d.reshape(len(d), -1)
                if name not in out:
                    out[name] = np.full((nu * nv, d.shape[1]), np.nan)
                out[name][where] = wa[:, None] * d[a] + wb[:, None] * d[b] + wc[:, None] * d[c]
    return out


def outline(pieces, run, inside):
    """Edges of the hole that the car leaves in the cut, without the domain walls."""
    joined = vtkAppendPolyData()
    for piece in pieces:
        bare = vtkPolyData()
        bare.CopyStructure(piece)
        joined.AddInputData(bare)
    clean = vtkCleanPolyData()
    clean.SetInputConnection(joined.GetOutputPort())
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(1e-7 * np.linalg.norm(run.high - run.low))
    edges = vtkFeatureEdges()
    edges.SetInputConnection(clean.GetOutputPort())
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.ManifoldEdgesOff()
    edges.ColoringOff()
    edges.Update()
    lines = edges.GetOutput()
    if not lines.GetNumberOfLines():
        return np.zeros((0, 3)), np.zeros((0, 2), np.int64)
    xyz = vtk_to_numpy(lines.GetPoints().GetData()).astype(float)
    pair = vtk_to_numpy(lines.GetLines().GetConnectivityArray()).reshape(-1, 2)
    near = 1e-5 * (run.high - run.low).max()
    on_wall = np.hstack((np.abs(xyz - run.low) < near, np.abs(xyz - run.high) < near))
    keep = ~(on_wall[pair[:, 0]] & on_wall[pair[:, 1]]).any(axis=1)
    keep &= inside(xyz)[pair].all(axis=1)
    used, pair = np.unique(pair[keep], return_inverse=True)
    return xyz[used], pair.reshape(-1, 2).astype(np.int64)


def write_lines(output, xyz, pair):
    points, cells = vtkPoints(), vtkCellArray()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz), deep=1))
    cells.SetData(2, numpy_to_vtkIdTypeArray(np.ascontiguousarray(pair).ravel(), deep=1))
    output.SetPoints(points)
    output.SetLines(cells)


def named(data, name):
    array = numpy_to_vtk(np.ascontiguousarray(data, float), deep=1)
    array.SetName(name)
    return array


# The Properties panel, from top to bottom. The last three are set by the macro.
PANEL = """
        <IntVectorProperty name="Quantity" command="SetQuantity"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            QUANTITY_ENTRIES
          </EnumerationDomain>
        </IntVectorProperty>
        <StringVectorProperty name="OtherArray" label="Array" command="SetOtherArray"
                              number_of_elements="1">
          <ArrayListDomain name="array_list" input_domain_name="none">
            <RequiredProperties><Property name="Input" function="Input"/></RequiredProperties>
          </ArrayListDomain>
          <Hints><PropertyWidgetDecorator type="GenericDecorator" mode="visibility"
                                          property="Quantity" value="11"/></Hints>
        </StringVectorProperty>
        <IntVectorProperty name="Component" command="SetComponent"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Magnitude"/>
            <Entry value="1" text="X"/>
            <Entry value="2" text="Y"/>
            <Entry value="3" text="Z"/>
          </EnumerationDomain>
          <Documentation>Only used for vector arrays.</Documentation>
          <Hints><PropertyWidgetDecorator type="GenericDecorator" mode="visibility"
                                          property="Quantity" value="11"/></Hints>
        </IntVectorProperty>
        <IntVectorProperty name="SwapRuns" label="Swap Runs" command="SetSwapRuns"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>
        <DoubleVectorProperty name="Origin" label="Origin" command="SetOrigin"
                              number_of_elements="3" default_values="0 0 0">
        </DoubleVectorProperty>
        <DoubleVectorProperty name="Normal" label="Normal" command="SetNormal"
                              number_of_elements="3" default_values="1 0 0">
        </DoubleVectorProperty>
        <PropertyGroup label="Plane" panel_widget="InteractivePlane">
          <Property function="Origin" name="Origin"/>
          <Property function="Normal" name="Normal"/>
          <Property function="Input" name="Input"/>
        </PropertyGroup>
        <IntVectorProperty name="Region" command="SetRegion"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Around the Car"/>
            <Entry value="1" text="Whole Domain"/>
          </EnumerationDomain>
        </IntVectorProperty>
        <DoubleVectorProperty name="Margin" label="Margin" command="SetMargin"
                              number_of_elements="1" default_values="0.4">
          <DoubleRangeDomain name="range" min="0" max="3"/>
        </DoubleVectorProperty>
        <IntVectorProperty name="Resolution" label="Resolution" command="SetResolution"
                              number_of_elements="1" default_values="800">
          <IntRangeDomain name="range" min="100" max="3000"/>
        </IntVectorProperty>
        <DoubleVectorProperty name="FreestreamSpeed" label="Freestream Speed" command="SetFreestreamSpeed"
                              number_of_elements="1" default_values="0">
        </DoubleVectorProperty>
        <DoubleVectorProperty name="Density" label="Density" command="SetDensity"
                              number_of_elements="1" default_values="1.225">
        </DoubleVectorProperty>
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
        <DoubleVectorProperty name="CustomColorRange" label="Custom Color Range" command="SetCustomColorRange"
                              number_of_elements="2" default_values="-1 1">
        </DoubleVectorProperty>
        <IntVectorProperty name="FlowX" label="FlowX" command="SetFlowX"
                              number_of_elements="1" default_values="1" panel_visibility="never">
        </IntVectorProperty>
        <StringVectorProperty name="PressureName" label="PressureName" command="SetPressureName"
                              number_of_elements="1" default_values="pressure" panel_visibility="never">
        </StringVectorProperty>
        <StringVectorProperty name="VelocityName" label="VelocityName" command="SetVelocityName"
                              number_of_elements="1" default_values="velocity" panel_visibility="never">
        </StringVectorProperty>"""


@smproxy.filter(name='SliceDelta', label='Slice Delta')
@smproperty.xml(PANEL)
@smproperty.xml("""
    <OutputPort name="Slice" index="0"/>
    <OutputPort name="New outline" index="1"/>
    <OutputPort name="Baseline outline" index="2"/>
    <OutputPort name="New car" index="3"/>""")
@smproperty.input(name='NewRun', port_index=1)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class SliceDelta(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=2, nOutputPorts=4, outputType='vtkPolyData')
        self.origin, self.normal = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        self.quantity, self.other, self.component, self.swap = 0, '', 0, 0
        self.whole, self.margin, self.resolution = 0, 0.4, 800
        self.speed, self.density = 0.0, 1.225
        self.colormap, self.custom, self.limits = 0, 0, (-1.0, 1.0)
        self.flow_x, self.pressure, self.velocity = 1, 'pressure', 'velocity'
        self.runs = [None, None]

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    def SetQuantity(self, value):
        self._set('quantity', value)

    def SetOtherArray(self, value):
        self._set('other', value or '')

    def SetComponent(self, value):
        self._set('component', value)

    def SetSwapRuns(self, value):
        self._set('swap', value)

    def SetOrigin(self, x, y, z):
        self._set('origin', (x, y, z))

    def SetNormal(self, x, y, z):
        self._set('normal', (x, y, z))

    def SetRegion(self, value):
        self._set('whole', value)

    def SetMargin(self, value):
        self._set('margin', max(0.0, value))

    def SetResolution(self, value):
        self._set('resolution', max(2, value))

    def SetFreestreamSpeed(self, value):
        self._set('speed', value)

    def SetDensity(self, value):
        self._set('density', value)

    def SetColormap(self, value):
        self._set('colormap', value)

    def SetUseCustomColorRange(self, value):
        self._set('custom', value)

    def SetCustomColorRange(self, low, high):
        self._set('limits', (low, high))

    def SetFlowX(self, value):
        self._set('flow_x', value)

    def SetPressureName(self, value):
        self._set('pressure', value)

    def SetVelocityName(self, value):
        self._set('velocity', value)

    def load(self, inputs):
        """Both runs, rebuilt only when their data has changed."""
        for port, label in enumerate(('baseline', 'new')):
            data = vtkDataObject.GetData(inputs[port], 0)
            stamp = [(b.GetAddressAsString('vtkObject'), b.GetMTime()) for b in leaves(data) if b is not None]
            if self.runs[port] is None or self.runs[port].stamp != stamp:
                self.runs[port] = None              # frees the old one first
                run = Run(data, label)
                run.stamp = stamp
                self.runs[port] = run
        runs = self.runs[::-1] if self.swap else list(self.runs)
        for run, label in zip(runs, ('baseline', 'new')):
            run.label = label
        return runs

    def arrays(self, run):
        """Names of the arrays that the chosen quantity is made from."""
        q = self.quantity
        if q == OTHER:
            if not self.other:
                raise RuntimeError('Choose an array under Array.')
            return [run.find(self.other)]
        if q == CP:
            return [run.find(self.pressure)]
        velocity = run.find(self.velocity)
        if q == CPT:
            return [run.find(self.pressure), velocity]
        if q in (WX, WY, WZ, WMAG):
            return [VORTICITY + '|' + velocity]
        return [Q_CRITERION + '|' + velocity] if q == Q else [velocity]

    def evaluate(self, run, data):
        """The chosen quantity on the grid, from the interpolated arrays."""
        q, first = self.quantity, data[0]
        if q in (CPT, CP):
            speed = self.speed or run.speed_at_inlet(run.find(self.velocity), self.flow_x)
            head = 0.5 * self.density * speed ** 2
            if not head > 0:
                raise RuntimeError('Density must be above zero.')
            run.used_speed = speed
            top = first[:, 0]
            if np.nanmedian(top) > 5e4:
                print('  WARNING: pressure of the %s run looks absolute, not gauge.' % run.label)
            if q == CPT:
                top = top + 0.5 * self.density * (data[1] ** 2).sum(axis=1)
            return top / head
        if q in (VX, VY, VZ):
            return first[:, q - VX]
        if q in (WX, WY, WZ):
            return first[:, q - WX]
        if first.shape[1] == 1:
            return first[:, 0]
        if q == OTHER and self.component:
            if self.component > first.shape[1]:
                raise RuntimeError('"%s" has no such component.' % self.other)
            return first[:, self.component - 1]
        return np.linalg.norm(first, axis=1)

    def RequestData(self, request, inputs, outputs):
        if self.custom and self.limits[1] <= self.limits[0]:
            raise RuntimeError('Custom color range: the maximum must be above the minimum.')
        origin, normal = np.array(self.origin, float), np.array(self.normal, float)
        if not np.linalg.norm(normal) > 0:
            raise RuntimeError('The plane normal must not be zero.')
        normal /= np.linalg.norm(normal)
        base, new = runs = self.load(inputs)

        # The part of the plane to fill: a box seen along the plane's normal
        low, high = np.maximum(base.low, new.low), np.minimum(base.high, new.high)
        if (high <= low).any():
            raise RuntimeError('The two runs do not overlap. Check their origin and units.')
        cars = base.car_blocks + new.car_blocks
        if not self.whole and cars:
            a, b = box(cars)
            length = b[0] - a[0]
            a, b = a - self.margin, b + self.margin
            if self.flow_x > 0:                     # room for the wake
                b[0] += length
            else:
                a[0] -= length
            low, high = np.maximum(low, a), np.minimum(high, b)
        elif not self.whole:
            print('  No car surfaces in the data, so the whole domain is shown.')
        across, up = plane_axes(normal)
        corners = np.array([[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - origin
        start = np.array([(corners @ d).min() for d in (across, up)])
        size = np.array([(corners @ d).max() for d in (across, up)]) - start
        spacing = size.max() / (self.resolution - 1)
        nu, nv = np.maximum(np.floor(size / spacing + 1e-6).astype(int) + 1, 2)

        pieces = []
        result = []
        for run in runs:
            names = self.arrays(run)
            cut = run.cut(names, origin, normal)
            for nudge in (1e-6, -1e-6):             # exactly on the edge of the domain,
                if not cut:                         # such as a symmetry plane
                    shift = nudge * np.linalg.norm(run.high - run.low) * normal
                    cut = run.cut(names, origin + shift, normal)
            pieces.append(cut)
            names = [n.split('|')[0] for n in names]
            data = sample(pieces[-1], names, start, spacing, (nu, nv), origin, across, up)
            if len(data) < len(names):
                raise RuntimeError('The plane does not cut the %s run. Move it into the '
                                   'domain.' % run.label)
            result.append(self.evaluate(run, [data[n] for n in names]))
        delta = result[1] - result[0]
        good = np.isfinite(delta)
        if not good.any():
            raise RuntimeError('The two runs share no air on this plane.')

        # Keep the grid squares whose four corners are in the air of both runs
        mask = good.reshape(nu, nv)
        full = mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]
        corner = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1))[full]
        quads = np.column_stack((corner, corner + nv, corner + nv + 1, corner + 1))
        used = np.unique(quads)
        renumber = np.zeros(nu * nv, np.int64)
        renumber[used] = np.arange(len(used))
        u, v = start[0] + (used // nv) * spacing, start[1] + (used % nv) * spacing
        xyz = origin + u[:, None] * across + v[:, None] * up
        plot = vtkPolyData.GetData(outputs, 0)
        points, cells = vtkPoints(), vtkCellArray()
        points.SetData(numpy_to_vtk(xyz, deep=1))
        cells.SetData(4, numpy_to_vtkIdTypeArray(renumber[quads].ravel(), deep=1))
        plot.SetPoints(points)
        plot.SetPolys(cells)
        plot.GetPointData().SetScalars(named(delta[used], 'Delta'))
        plot.GetPointData().AddArray(named(result[0][used], 'Baseline'))
        plot.GetPointData().AddArray(named(result[1][used], 'New'))

        # Colors are centered on zero. The top 1% is left out of the range, because a
        # few points next to the walls would otherwise wash out everything else.
        largest = np.percentile(np.abs(delta[used]), 99) if len(used) else 0
        largest = largest or (np.abs(delta[used]).max() if len(used) else 0) or 1.0
        limits = self.limits if self.custom else (-largest, largest)
        plot.GetFieldData().AddArray(named(limits, 'Color limits'))

        def inside(p):
            p = p - origin
            return ((p @ across >= start[0]) & (p @ across <= start[0] + size[0])
                    & (p @ up >= start[1]) & (p @ up <= start[1] + size[1]))

        write_lines(vtkPolyData.GetData(outputs, 1), *outline(pieces[1], new, inside))
        write_lines(vtkPolyData.GetData(outputs, 2), *outline(pieces[0], base, inside))
        vtkPolyData.GetData(outputs, 3).ShallowCopy(new.surface())

        print('Slice delta at (%.4g, %.4g, %.4g), normal (%.3g, %.3g, %.3g), points %.3g apart'
              % (*origin, *normal, spacing))
        print('  Delta from %.4g to %.4g, RMS %.4g'
              % (delta[good].min(), delta[good].max(), np.sqrt((delta[good] ** 2).mean())))
        if self.quantity in (CPT, CP):
            speeds = base.used_speed, new.used_speed
            print('  Freestream speed: baseline %.4g, new %.4g%s'
                  % (*speeds, '' if self.speed else ' (read from the inlet)'))
        return 1
'''


def menu(names):
    return '\n'.join('<Entry value="%d" text="%s"/>' % item for item in enumerate(names))


def load_filter():
    if not hasattr(paraview.simple, 'SliceDelta'):
        code = FILTER_PLUGIN.replace('QUANTITY_ENTRIES', menu(q[0] for q in QUANTITIES))
        code = code.replace('COLORMAP_ENTRIES', menu(COLORMAPS))
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'slice_delta_filter.py')
        with open(path, 'w') as f:
            f.write(code)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def pick_runs():
    """The two selected runs, or the only two files open. The first opened comes first."""
    sources = sorted(GetSources().items(), key=lambda item: int(item[0][1]))
    chosen = []
    model = servermanager.ProxyManager().GetSelectionModel('ActiveSources')
    if model is not None:
        ids = set()
        for i in range(model.GetNumberOfSelectedProxies()):
            proxy = model.GetSelectedProxy(i)
            if proxy.IsA('vtkSMOutputPort'):
                proxy = proxy.GetSourceProxy()
            ids.add(proxy.GetGlobalID())
        chosen = [s for s in sources if s[1].SMProxy.GetGlobalID() in ids]
    if len(chosen) != 2:
        chosen = [s for s in sources if file_name(s[1])]
    if len(chosen) != 2:
        raise RuntimeError('Select the two runs to compare in the Pipeline Browser '
                           '(Ctrl+click), then run this macro again.')
    chosen.sort(key=lambda item: file_id(item[1]))
    runs = [source for _, source in chosen]
    labels = [key[0] for key, _ in chosen]
    if labels[0] == labels[1]:             # same file name: tell them apart by folder
        folders = [os.path.basename(os.path.dirname(file_name(s))) for s in runs]
        labels = (folders if all(folders) and folders[0] != folders[1]
                  else [labels[0] + ' (1)', labels[1] + ' (2)'])
    return runs, labels


def file_id(source):
    """The id of the file that a source comes from. Ids count up as files are opened."""
    proxy = source.SMProxy
    while proxy.GetProperty('Input') and proxy.GetProperty('Input').GetNumberOfProxies():
        proxy = proxy.GetProperty('Input').GetProxy(0)
    return proxy.GetGlobalID()


def file_name(source):
    for name in ('CaseFileName', 'FileName', 'FileNames'):
        if source.SMProxy.GetProperty(name):
            value = source.GetPropertyValue(name)
            return str(value if isinstance(value, str) else (list(value) or [''])[0])
    return ''


def check_time(runs):
    """Runs saved with several steps open on the first one, which is rarely wanted."""
    now = GetAnimationScene().AnimationTime
    for run in runs:
        steps = getattr(run, 'TimestepValues', None)
        steps = [steps] if isinstance(steps, (int, float)) else list(steps or [])
        if len(steps) > 1 and now < steps[-1]:
            print('  NOTE: the files hold several time steps and ParaView is not on the '
                  'last one. Use the Last Frame button to see the final result.')
            return


def make_plot(runs):
    plot = paraview.simple.SliceDelta(registrationName='Slice delta', Input=runs[0],
                                      NewRun=runs[1])
    plot.Quantity = QUANTITY
    plot.FreestreamSpeed, plot.Density = FREESTREAM_SPEED, DENSITY
    plot.Colormap = COLORMAP
    plot.FlowX = FLOW_X
    plot.PressureName, plot.VelocityName = PRESSURE, VELOCITY
    b = runs[0].GetDataInformation().GetBounds()
    plot.Origin = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
    plot.UpdatePipeline()
    car = OutputPort(plot, 3).GetDataInformation()
    if car.GetNumberOfPoints():            # start in the middle of the car instead
        b = car.GetBounds()
        plot.Origin = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
        plot.UpdatePipeline()
    if plot.GetDataInformation().GetNumberOfPoints() == 0:
        Delete(plot)
        raise RuntimeError('No delta was computed. See the message above.')
    return plot


def apply_colormap(colors, name):
    """Apply a preset. Some have a longer name in ParaView 5."""
    presets = paraview.servermanager.vtkSMTransferFunctionPresets
    presets = presets.GetInstance() if hasattr(presets, 'GetInstance') else presets()
    if not presets.HasPreset(name):
        name += ' (matplotlib)'
    colors.ApplyPreset(name, True)


def follow_settings(view, plot, shown, key, labels):
    """Keep the colors, legend and key in step with the settings after each Apply."""
    colors = GetColorTransferFunction('Delta', shown, separate=True)
    colors.AutomaticRescaleRangeMode = 'Never'
    legend = GetScalarBar(colors, view)
    legend.TitleColor = legend.LabelColor = [0.15, 0.15, 0.15]
    legend.WindowLocation = 'Any Location'
    legend.Orientation = 'Horizontal'
    legend.Position = [0.3, 0.02]
    legend.ScalarBarLength = 0.4
    legend.HorizontalTitle = 1
    # Newer versions write number formats as {:.3g} instead of %.3g
    legend.RangeLabelFormat = '{:.3g}' if '{' in legend.RangeLabelFormat else '%.3g'
    last = {'busy': False}

    def setting(name):
        return plot.SMProxy.GetProperty(name).GetElement(0)

    def refresh(*_):
        if last['busy']:                   # the update below calls this again
            return
        last['busy'] = True
        try:
            plot.UpdatePipeline()          # the event can come before the new numbers
        finally:
            last['busy'] = False
        # Only touch what changed, so edits made in the Color Map Editor survive
        info = plot.GetDataInformation().DataInformation.GetFieldDataInformation()
        if info.GetArrayInformation('Color limits') is None:
            return
        limits = info.GetArrayInformation('Color limits').GetComponentRange(0)
        if last.get('colormap') != setting('Colormap'):
            last['colormap'] = setting('Colormap')
            apply_colormap(colors, COLORMAPS[last['colormap']])
        if last.get('limits') != limits:
            last['limits'] = limits
            colors.RescaleTransferFunction(*limits)
        text = QUANTITIES[setting('Quantity')][1]
        if text is None:
            text = setting('OtherArray')
        base, new = labels[::-1] if setting('SwapRuns') else labels
        legend.Title = 'Delta %s (new - baseline)' % text
        legend.ComponentTitle = ''
        words = 'New (black outline): %s\nBaseline (green outline): %s' % (new, base)
        if key.Text != words:
            key.Text = words

    refresh()
    plot.SMProxy.AddObserver('UpdateEvent', refresh)


def aim_camera(view, plot):
    """Look at the car from behind, above and to its right. Dragging rotates."""
    car = OutputPort(plot, 3).GetDataInformation()
    b = (car if car.GetNumberOfPoints() else plot.GetDataInformation()).GetBounds()
    middle = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
    size = max(b[2 * i + 1] - b[2 * i] for i in range(3))
    offset = (FLOW_X * 1.8, FLOW_X * 1.1, 0.9)
    view.CameraFocalPoint = middle
    view.CameraPosition = [m + size * o for m, o in zip(middle, offset)]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 0.65 * size
    view.CenterOfRotation = middle


def show_plot(plot, labels):
    layout = CreateLayout(name='Slice delta')
    view = CreateView('RenderView')
    if GetLayout(view) is not None:
        GetLayout(view).RemoveView(view)
    layout.AssignView(0, view)
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = 'Single Color'
    view.Background = [1.0, 1.0, 1.0]
    view.InteractionMode = '3D'
    view.OrientationAxesLabelColor = [0.15, 0.15, 0.15]

    shown = Show(OutputPort(plot, 0), view)
    shown.Representation = 'Surface'
    ColorBy(shown, ('POINTS', 'Delta'), separate=True)
    shown.Ambient, shown.Diffuse, shown.Specular = 1.0, 0.0, 0.0    # exact colors
    shown.SetScalarBarVisibility(view, True)

    for port, color, width in ((2, BASE_COLOR, 2.5), (1, NEW_COLOR, 2.0)):
        line = Show(OutputPort(plot, port), view)
        line.Representation = 'Wireframe'
        ColorBy(line, ('POINTS', ''))
        line.AmbientColor = line.DiffuseColor = color
        line.Ambient, line.Diffuse = 1.0, 0.0
        line.LineWidth = width

    if OutputPort(plot, 3).GetDataInformation().GetNumberOfPoints():
        car = Show(OutputPort(plot, 3), view)
        car.Representation = 'Surface'
        ColorBy(car, ('POINTS', ''))
        car.AmbientColor = car.DiffuseColor = [0.7, 0.72, 0.75]
        car.Opacity = 0.3

    key = Text(registrationName='Slice delta key')
    words = Show(key, view)
    words.WindowLocation = 'Upper Left Corner'
    words.Color = [0.15, 0.15, 0.15]
    words.FontSize = 14
    words.Justification = 'Left'
    follow_settings(view, plot, shown, key, labels)

    aim_camera(view, plot)
    Render(view)
    return view


def main():
    load_filter()
    runs, labels = pick_runs()
    print('Baseline: %s\nNew: %s' % tuple(labels))
    check_time(runs)
    plot = make_plot(runs)
    view = show_plot(plot, labels)
    SetActiveView(view)                    # brings its layout to the front
    SetActiveSource(plot)                  # so the plane and settings are on screen
    show = getattr(paraview.simple, 'ShowInteractiveWidgets',
                   getattr(paraview.simple, 'Show3DWidgets', None))
    if show:                               # turns on Show Plane
        show(plot)
    Render(view)


main()
