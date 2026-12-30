# ParaView macro: difference between two runs on a slice plane you can drag
#
# How to use
#   1. Open both runs. The volume results are needed (arrays in the air), not
#      only the car surfaces. Click Apply on both.
#   2. In the Pipeline Browser, select both runs (Ctrl+click) and run this macro.
#      The one opened first is the baseline. If exactly two files are open, you do
#      not need to select anything.
#   3. Click "Slice delta" in the Pipeline Browser. The plane works like the one in
#      ParaView's Slice filter: drag it or its arrow in the 3D view, type an Origin
#      and Normal, or use the X/Y/Z Normal buttons. Then click Apply.
#      Turn on Auto Apply (toolbar) to update each time you let go of the plane.
#      Other settings in the same panel:
#        Baseline Array, New Array   what to subtract: any array in each run's file.
#                      The two names may differ.
#        Component     for vectors such as velocity: Magnitude, X, Y or Z
#        Swap Runs     subtract the other way round
#        Resolution    sample points along the longer side of the slice. Higher is
#                      sharper and slower.
#        Colormap, Custom Color Range   The range is set from the first slice and
#                      stays put when the plane moves. It is set again only when you
#                      pick another array or component. Change it with a custom range
#                      here, or with ParaView's own rescale buttons.
#
#   The plot shows new minus baseline at the same point in space. Points inside
#   either car are blank. The slice covers the area around the car (MARGIN below),
#   plus one car length behind it for the wake. Outlines show both cars where the
#   plane cuts them.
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
#   Nothing else is calculated: the arrays are used as they are in the files. To
#   compare something the files lack, add it to both runs first (Calculator or
#   Gradient filter), then select those two results instead of the files.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------- settings for new plots ---
BASELINE_ARRAY = 'pressure'        # starting choices. If a run lacks the array, the
NEW_ARRAY = 'pressure'             # first one in its list is used.
COMPONENT = 'Magnitude'            # for vectors: 'Magnitude', 'X', 'Y' or 'Z'
MARGIN = 0.4                       # how far past the car the slice reaches, mesh units
COLORMAP = 'Cool to Warm'          # one of the names in COLORMAPS below

FLOW_X = 1                         # +1: air flows toward +X (nose points to -X)
                                   # -1: air flows toward -X (nose points to +X)
# ------------------------------------------------------------------------------

# Same order as the menus in the filter
COMPONENTS = ['Magnitude', 'X', 'Y', 'Z']
COLORMAPS = ['Cool to Warm', 'Viridis', 'Plasma', 'Turbo', 'Jet', 'Rainbow Uniform',
             'Black-Body Radiation', 'Grayscale']
NEW_COLOR, BASE_COLOR = [0.85, 0.0, 0.85], [0.0, 0.7, 0.3]     # outlines

# The filter behind the plot. The macro hands it to ParaView as a plugin, which is
# what puts its settings and the plane in the Properties panel.
FILTER_PLUGIN = r'''
import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkCellTypes, vtkDataObject,
                                           vtkGenericCell, vtkPlane, vtkPolyData)
from vtkmodules.vtkFiltersCore import (vtkAppendPolyData, vtkCellDataToPointData,
                                       vtkCleanPolyData, vtkFeatureEdges, vtkPlaneCutter)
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
        self.cutters = {}

    def on_car(self, block):
        """Leaves out the tunnel walls, inlet, outlet, symmetry plane and ground."""
        low, high = box([block])
        size, near = self.high - self.low, 1e-4 * (self.high - self.low)
        flat_ground = high[2] - self.low[2] < near[2]
        return not (high[0] - low[0] > 0.8 * size[0] or flat_ground
                    or low[0] < self.low[0] + near[0] or high[0] > self.high[0] - near[0]
                    or high[2] > self.high[2] - near[2])

    def check(self, name):
        """Stops with a list of the arrays there are, if the volume lacks this one."""
        found = {data.GetArrayName(k) for block in self.volumes
                 for data in (block.GetPointData(), block.GetCellData())
                 for k in range(data.GetNumberOfArrays())}
        if name not in found:
            raise RuntimeError('The %s run has no array "%s" in its volume. It has: %s.'
                               % (self.label, name, ', '.join(sorted(filter(None, found)))))

    def cutter(self, i, name):
        """Cuts volume block i. Kept, so its search tree is built only once."""
        if (i, name) not in self.cutters:
            block = self.volumes[i]
            bare = block.NewInstance()              # the mesh with only this array
            bare.CopyStructure(block)
            array = block.GetPointData().GetArray(name)
            if array is None:
                bare.GetCellData().AddArray(block.GetCellData().GetArray(name))
                convert = vtkCellDataToPointData()
                convert.SetInputData(bare)
                convert.Update()
                array = convert.GetOutput().GetPointData().GetArray(name)
                bare.GetCellData().Initialize()
            if array is None:
                print('  WARNING: skipped a volume block of the %s run without "%s".'
                      % (self.label, name))
                self.cutters[i, name] = None
                return None
            bare.GetPointData().AddArray(array)
            cutter = vtkPlaneCutter()
            cutter.SetInputData(bare)
            cutter.SetPlane(vtkPlane())
            cutter.ComputeNormalsOff()
            cutter.GeneratePolygonsOff()
            self.cutters[i, name] = cutter
        return self.cutters[i, name]

    def cut(self, name, origin, normal):
        """Triangles where the plane meets the volume, with one array on their points."""
        found = []
        for i in range(len(self.volumes)):
            cutter = self.cutter(i, name)
            if cutter is None:
                continue
            cutter.GetPlane().SetOrigin(origin)
            cutter.GetPlane().SetNormal(normal)
            cutter.Update()
            found += [piece for piece in leaves(cutter.GetOutputDataObject(0))
                      if piece is not None and piece.GetNumberOfPolys()]
        return found


def plane_axes(normal):
    """Directions across and up the slice. Up is as close to +Z as it can be."""
    up = np.array([0.0, 1.0, 0.0] if abs(normal[2]) > 0.999 else [0.0, 0.0, 1.0])
    up = up - normal * (up @ normal)
    up /= np.linalg.norm(up)
    return np.cross(up, normal), up


def sample(pieces, name, start, spacing, shape, origin, across, up):
    """Linear interpolation from the cut triangles onto the grid. NaN = no air there."""
    nu, nv = shape
    out = None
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
        d = vtk_to_numpy(piece.GetPointData().GetArray(name)).astype(float)
        d = d.reshape(len(d), -1)
        if out is None:
            out = np.full((nu * nv, d.shape[1]), np.nan)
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
            out[where] = wa[:, None] * d[a] + wb[:, None] * d[b] + wc[:, None] * d[c]
    return out


def outline(pieces, run, inside):
    """Edges of the hole that the car leaves in the cut, without the domain walls."""
    joined = vtkAppendPolyData()
    for piece in pieces:
        joined.AddInputData(piece)
    clean = vtkCleanPolyData()
    clean.SetInputConnection(joined.GetOutputPort())
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(1e-7 * np.linalg.norm(run.high - run.low))
    edges = vtkFeatureEdges()
    edges.SetInputConnection(clean.GetOutputPort())
    edges.FeatureEdgesOff()                 # leaves only the boundary edges
    edges.NonManifoldEdgesOff()
    edges.Update()
    lines = edges.GetOutput()
    xyz = vtk_to_numpy(lines.GetPoints().GetData()).astype(float)
    pair = vtk_to_numpy(lines.GetLines().GetConnectivityArray()).reshape(-1, 2)
    near = 1e-5 * (run.high - run.low).max()
    on_wall = np.hstack((np.abs(xyz - run.low) < near, np.abs(xyz - run.high) < near))
    keep = ~(on_wall[pair[:, 0]] & on_wall[pair[:, 1]]).any(axis=1)
    keep &= inside(xyz)[pair].all(axis=1)
    used, pair = np.unique(pair[keep], return_inverse=True)
    return xyz[used], pair.reshape(-1, 2)


def write(output, xyz, corners, place):
    """Points and cells into output. place is its SetPolys or SetLines."""
    points, cells = vtkPoints(), vtkCellArray()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz), deep=1))
    cells.SetData(corners.shape[1],
                  numpy_to_vtkIdTypeArray(corners.astype(np.int64).ravel(), deep=1))
    output.SetPoints(points)
    place(cells)


def named(data, name):
    array = numpy_to_vtk(np.ascontiguousarray(data, float), deep=1)
    array.SetName(name)
    return array


# The Properties panel, from top to bottom. The last two are set by the macro.
PANEL = """
        <StringVectorProperty name="BaselineArray" label="Baseline Array"
                              command="SetBaselineArray"
                              number_of_elements="1">
          <ArrayListDomain name="array_list" input_domain_name="none">
            <RequiredProperties><Property name="Input" function="Input"/></RequiredProperties>
          </ArrayListDomain>
        </StringVectorProperty>
        <StringVectorProperty name="NewArray" label="New Array" command="SetNewArray"
                              number_of_elements="1">
          <ArrayListDomain name="array_list" input_domain_name="none">
            <RequiredProperties><Property name="NewRun" function="Input"/></RequiredProperties>
          </ArrayListDomain>
        </StringVectorProperty>
        <IntVectorProperty name="Component" command="SetComponent"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            COMPONENT_ENTRIES
          </EnumerationDomain>
          <Documentation>Only used for vector arrays.</Documentation>
        </IntVectorProperty>
        <IntVectorProperty name="SwapRuns" label="Swap Runs" command="SetSwapRuns"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>
        <DoubleVectorProperty name="Origin" command="SetOrigin"
                              number_of_elements="3" default_values="0 0 0"/>
        <DoubleVectorProperty name="Normal" command="SetNormal"
                              number_of_elements="3" default_values="1 0 0"/>
        <PropertyGroup label="Plane" panel_widget="InteractivePlane">
          <Property function="Origin" name="Origin"/>
          <Property function="Normal" name="Normal"/>
          <Property function="Input" name="Input"/>
        </PropertyGroup>
        <IntVectorProperty name="Resolution" command="SetResolution"
                              number_of_elements="1" default_values="800">
          <IntRangeDomain name="range" min="100" max="3000"/>
          <Documentation>Sample points along the longer side of the slice.</Documentation>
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
                              number_of_elements="2" default_values="-1 1"/>
        <DoubleVectorProperty name="Margin" command="SetMargin" number_of_elements="1"
                              default_values="0.4" panel_visibility="never"/>
        <IntVectorProperty name="FlowX" command="SetFlowX"
                              number_of_elements="1"
                              default_values="1" panel_visibility="never"/>"""


def setter(name):
    """A method that ParaView calls when a setting changes."""
    def change(self, *value):
        value = value if len(value) > 1 else value[0]
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()
    return change


@smproxy.filter(name='SliceDeltaPlot', label='Slice Delta Plot')
@smproperty.xml(PANEL)
@smproperty.xml("""
    <OutputPort name="Slice" index="0"/>
    <OutputPort name="New outline" index="1"/>
    <OutputPort name="Baseline outline" index="2"/>""")
@smproperty.input(name='NewRun', port_index=1)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class SliceDeltaPlot(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=2, nOutputPorts=3, outputType='vtkPolyData')
        # ParaView replaces these with the values in the panel
        self.base_array = self.new_array = None
        self.origin, self.normal = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        self.component = self.swap = self.colormap = self.custom = 0
        self.resolution, self.margin, self.flow_x = 800, 0.4, 1
        self.limits = (-1.0, 1.0)
        self.runs = [None, None]

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    SetBaselineArray, SetNewArray = setter('base_array'), setter('new_array')
    SetComponent, SetSwapRuns = setter('component'), setter('swap')
    SetOrigin, SetNormal = setter('origin'), setter('normal')
    SetResolution, SetColormap = setter('resolution'), setter('colormap')
    SetMargin, SetFlowX = setter('margin'), setter('flow_x')
    SetUseCustomColorRange, SetCustomColorRange = setter('custom'), setter('limits')

    def load(self, inputs):
        """Both runs, rebuilt only when their data has changed. Each keeps its own array."""
        for port, label in enumerate(('baseline', 'new')):
            data = vtkDataObject.GetData(inputs[port], 0)
            stamp = [(b.GetAddressAsString('vtkObject'), b.GetMTime())
                     for b in leaves(data) if b is not None]
            if self.runs[port] is None or self.runs[port].stamp != stamp:
                self.runs[port] = None              # frees the old one first
                self.runs[port] = Run(data, label)
                self.runs[port].stamp = stamp
        for run, name in zip(self.runs, (self.base_array, self.new_array)):
            if not name:
                raise RuntimeError('Choose an array for each run.')
            run.check(name)
            run.array = name
        runs = self.runs[::-1] if self.swap else self.runs
        for run, label in zip(runs, ('baseline', 'new')):
            run.label = label
        return runs

    def scalar(self, data):
        """One number per point: the array itself, or the chosen part of a vector."""
        if data.shape[1] == 1:
            return data[:, 0]
        if self.component:
            return data[:, self.component - 1]
        return np.linalg.norm(data, axis=1)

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
        if cars:
            a, b = box(cars)
            length = b[0] - a[0]
            a, b = a - self.margin, b + self.margin
            if self.flow_x > 0:                     # room for the wake
                b[0] += length
            else:
                a[0] -= length
            low, high = np.maximum(low, a), np.minimum(high, b)
        else:
            print('  No car surfaces in the data, so the whole domain is shown.')
        across, up = plane_axes(normal)
        corners = np.array([[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - origin
        start = np.array([(corners @ d).min() for d in (across, up)])
        size = np.array([(corners @ d).max() for d in (across, up)]) - start
        spacing = size.max() / (self.resolution - 1)
        nu, nv = np.maximum(np.floor(size / spacing + 1e-6).astype(int) + 1, 2)

        pieces, result, vector = [], [], False
        for run in runs:
            cut = run.cut(run.array, origin, normal)
            for nudge in (1e-6, -1e-6):             # exactly on the edge of the domain,
                if not cut:                         # such as a symmetry plane
                    shift = nudge * np.linalg.norm(run.high - run.low) * normal
                    cut = run.cut(run.array, origin + shift, normal)
            pieces.append(cut)
            data = sample(cut, run.array, start, spacing, (nu, nv), origin, across, up)
            if data is None:
                raise RuntimeError('The plane does not cut the %s run. Move it into the '
                                   'domain.' % run.label)
            vector = vector or data.shape[1] > 1
            result.append(self.scalar(data))
        delta = result[1] - result[0]

        # Keep the grid squares whose four corners are in the air of both runs
        mask = np.isfinite(delta).reshape(nu, nv)
        full = mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]
        corner = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1))[full]
        quads = np.column_stack((corner, corner + nv, corner + nv + 1, corner + 1))
        used, quads = np.unique(quads, return_inverse=True)
        if not len(used):
            raise RuntimeError('The two runs share no air on this plane.')
        u, v = start[0] + (used // nv) * spacing, start[1] + (used % nv) * spacing
        xyz = origin + u[:, None] * across + v[:, None] * up
        plot = vtkPolyData.GetData(outputs, 0)
        write(plot, xyz, quads.reshape(-1, 4), plot.SetPolys)
        delta = delta[used]
        plot.GetPointData().SetScalars(named(delta, 'Delta'))
        plot.GetPointData().AddArray(named(result[0][used], 'Baseline'))
        plot.GetPointData().AddArray(named(result[1][used], 'New'))

        # Colors are centered on zero. The top 1% is left out of the range, because a
        # few points next to the walls would otherwise wash out everything else.
        largest = np.percentile(np.abs(delta), 99) or np.abs(delta).max() or 1.0
        limits = self.limits if self.custom else (-largest, largest)
        plot.GetFieldData().AddArray(named(limits, 'Color limits'))
        plot.GetFieldData().AddArray(named([vector], 'Vector'))

        def inside(p):
            p = p - origin
            return ((p @ across >= start[0]) & (p @ across <= start[0] + size[0])
                    & (p @ up >= start[1]) & (p @ up <= start[1] + size[1]))

        for port, cut, run in ((1, pieces[1], new), (2, pieces[0], base)):
            lines = vtkPolyData.GetData(outputs, port)
            write(lines, *outline(cut, run, inside), lines.SetLines)
        if new.car_blocks:                      # for the macro, to aim the camera
            for axis, ends in zip('XYZ', zip(*box(new.car_blocks))):
                plot.GetFieldData().AddArray(named(ends, 'Car ' + axis))
        return 1
'''


def menu(names):
    return '\n'.join('<Entry value="%d" text="%s"/>' % item for item in enumerate(names))


def load_filter():
    if not hasattr(paraview.simple, 'SliceDeltaPlot'):
        code = FILTER_PLUGIN.replace('COMPONENT_ENTRIES', menu(COMPONENTS))
        code = code.replace('COLORMAP_ENTRIES', menu(COLORMAPS))
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'slice_delta_filter.py')
        with open(path, 'w') as f:
            f.write(code)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def pick_runs():
    """The two selected runs, or the only two files open. The first opened comes first."""
    sources = sorted(GetSources().items(), key=lambda item: file_id(item[1]))
    model = servermanager.ProxyManager().GetSelectionModel('ActiveSources')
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
    for name in ('CaseFileName', 'FileName'):
        if source.SMProxy.GetProperty(name):
            value = source.GetPropertyValue(name)
            return value if isinstance(value, str) else value[0]
    return ''


def check_time():
    """Runs saved with several steps open on the first one, which is rarely wanted."""
    steps = GetTimeKeeper().TimestepValues
    if hasattr(steps, '__len__') and len(steps) > 1 and GetTimeKeeper().Time < steps[-1]:
        print('  NOTE: the files hold several time steps and ParaView is not on the last '
              'one. Use the Last Frame button to see the final result.')


def field_range(plot, name):
    """Lowest and highest value of an array in the slice's field data, if it is there."""
    info = plot.GetDataInformation().DataInformation.GetFieldDataInformation()
    array = info.GetArrayInformation(name)
    return None if array is None else array.GetComponentRange(0)


def car_bounds(plot):
    ends = [field_range(plot, 'Car ' + axis) for axis in 'XYZ']
    return None if None in ends else [end for pair in ends for end in pair]


def center(b):
    return [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]


def make_plot(runs):
    plot = paraview.simple.SliceDeltaPlot(registrationName='Slice delta', Input=runs[0],
                                          NewRun=runs[1])
    for name, wanted in (('BaselineArray', BASELINE_ARRAY), ('NewArray', NEW_ARRAY)):
        if wanted in plot.GetProperty(name).GetAvailable():
            setattr(plot, name, wanted)
    plot.Component, plot.Colormap = COMPONENT, COLORMAP
    plot.Margin, plot.FlowX = MARGIN, FLOW_X
    plot.Origin = center(runs[0].GetDataInformation().GetBounds())
    plot.UpdatePipeline()
    if plot.GetDataInformation().GetNumberOfPoints() == 0:
        Delete(plot)
        raise RuntimeError('No delta was computed. See the message above.')
    if car_bounds(plot):                   # start in the middle of the car instead
        plot.Origin = center(car_bounds(plot))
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
    legend.WindowLocation = 'Any Location'
    legend.Orientation = 'Horizontal'
    legend.Position = [0.3, 0.02]
    legend.ScalarBarLength = 0.4
    legend.HorizontalTitle = 1
    # Newer versions write number formats as {:.3g} instead of %.3g
    legend.RangeLabelFormat = '{:.3g}' if '{' in legend.RangeLabelFormat else '%.3g'
    last = {}

    def setting(name):
        return plot.SMProxy.GetProperty(name).GetElement(0)

    def refresh(*_):
        if last.get('busy'):               # the update below calls this again
            return
        last['busy'] = True
        plot.UpdatePipeline()              # the event can come before the new numbers
        last['busy'] = False
        # Only touch what changed, so edits made in the Color Map Editor survive
        limits = field_range(plot, 'Color limits')
        if limits is None:
            return
        if last.get('colormap') != setting('Colormap'):
            last['colormap'] = setting('Colormap')
            apply_colormap(colors, COLORMAPS[last['colormap']])
        # Moving the plane must not change the range, only a new quantity or custom range
        custom = setting('UseCustomColorRange')
        reason = [setting(name) for name in ('BaselineArray', 'NewArray', 'Component')]
        reason.append(limits if custom else None)
        if last.get('reason') != reason:
            last['reason'] = reason
            colors.RescaleTransferFunction(*limits)
        names = [setting('BaselineArray'), setting('NewArray')]
        base, new = labels
        if setting('SwapRuns'):
            names.reverse()
            base, new = new, base
        legend.Title = ('Delta %s (new - baseline)' % names[1] if names[0] == names[1]
                        else '%s (new) - %s (baseline)' % (names[1], names[0]))
        if field_range(plot, 'Vector')[0]:
            legend.Title += ', ' + COMPONENTS[setting('Component')]
        key.Text = 'New (magenta outline): %s\nBaseline (green outline): %s' % (new, base)

    refresh()
    plot.SMProxy.AddObserver('UpdateEvent', refresh)


def aim_camera(view, plot):
    """Look at the car from behind, above and to its right. Dragging rotates."""
    b = car_bounds(plot) or plot.GetDataInformation().GetBounds()
    middle = center(b)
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

    key = Text(registrationName='Slice delta key')
    words = Show(key, view)
    words.WindowLocation = 'Upper Left Corner'
    words.FontSize = 14
    words.Justification = 'Left'
    follow_settings(view, plot, shown, key, labels)

    aim_camera(view, plot)
    Render(view)                           # before the plane shows, or it resets the camera
    return view


def main():
    load_filter()
    runs, labels = pick_runs()
    print('Baseline: %s\nNew: %s' % tuple(labels))
    check_time()
    plot = make_plot(runs)
    view = show_plot(plot, labels)
    SetActiveView(view)                    # brings its layout to the front
    SetActiveSource(plot)                  # so the plane and settings are on screen
    ShowInteractiveWidgets(plot)           # turns on Show Plane
    Render(view)


main()
