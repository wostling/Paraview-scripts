# ParaView macro: downforce, lift or drag as a 3D surface above the car
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. It opens a layout with the selected parts and the surface
#      above them. Drag to rotate: the surface is part of the same 3D view, so it
#      turns with the car.
#   3. To change it, click "Force surface" in the Pipeline Browser. In the
#      Properties panel set these, then click Apply:
#        Quantity      Downforce (+ is down), Lift (+ is up) or Drag (+ is rearward)
#        X Bins        how many along the car
#        Y Bins        how many across the car
#        Colormap      common choices. For any other, use the preset button under
#                      Coloring in the same panel.
#        Custom Color Range   optional, keeps colors the same between designs
#        Surface Height       height of the largest value, as a fraction of the
#                             length of the selected parts. Only for looks.
#        Gap                  space between the car and the surface, same units
#   Totals and warnings are printed to View > Output Messages (or the Python Shell).
#   The plot also updates when you change the Extract Block.
#   Before loading a saved state file that uses this plot, run this macro once so
#   that ParaView knows the filter. An error about selecting the Extract Block is
#   fine at that point. In a loaded state the color range and Colormap menu do not
#   follow your changes; run the macro again for that.
#
# Axes: +X rearward, +Z up, +Y to the driver's right.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   The X-Y bounding box of the selected parts is divided into X Bins by Y Bins, so
#   the plot ends exactly where the parts end. Each surface triangle is cut along the
#   bin edges and its force shared by the area inside each bin. Everything at the same
#   X and Y (top and bottom skins, stacked flaps) adds up in one bin. Values are force
#   divided by the bin's plan area [N/m2], so they do not grow or shrink with bin size.
#   The surface passes through each bin's value at the bin's center.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------- settings for new plots ---
PRESSURE = 'pressure'              # scalar, gauge pressure
SHEAR    = 'wall_shear_stress'     # vector

QUANTITY = 'Downforce'             # 'Downforce', 'Lift' or 'Drag'
X_BINS = 100
Y_BINS = 50
COLORMAP = 'Cool to Warm'          # one of the names in COLORMAPS below

FLOW_X = 1                         # +1: air flows toward +X (nose points to -X)
                                   # -1: air flows toward -X (nose points to +X)
NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

# Same order as the Colormap menu in the filter
COLORMAPS = ['Cool to Warm', 'Viridis', 'Plasma', 'Turbo', 'Jet', 'Rainbow Uniform',
             'Black-Body Radiation', 'Grayscale']
ARRAY = 'Surface force per area'

# The filter behind the plot. The macro hands it to ParaView as a plugin, which is
# what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkDataObject, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray

QUANTITIES = ('Downforce', 'Lift', 'Drag')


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


def on_triangles(poly, name, tri):
    """Value on each triangle, from point data (corner average) or cell data."""
    a = poly.GetPointData().GetArray(name)
    if a is not None:
        return vtk_to_numpy(a).astype(float)[tri].mean(axis=1)
    a = poly.GetCellData().GetArray(name)
    return None if a is None else vtk_to_numpy(a).astype(float)


def triangle_forces(data, pressure, shear_name, flow_x, normal_sign):
    """Corners (n, 3, 3) and force vector (n, 3) of every surface triangle."""
    corners, forces, shears, areas, pressures = [], [], [], [], []
    missing = volume = 0
    for block in leaves(data):
        if block is None or not block.IsA('vtkDataSet') or block.GetNumberOfCells() == 0:
            continue
        if block.GetCell(0).GetCellDimension() == 3:
            volume += 1
            continue
        surface = vtkDataSetSurfaceFilter()
        surface.SetInputData(block)
        triangles = vtkTriangleFilter()
        triangles.PassVertsOff()
        triangles.PassLinesOff()
        triangles.SetInputConnection(surface.GetOutputPort())
        triangles.Update()
        poly = triangles.GetOutput()
        if poly.GetNumberOfCells() == 0:
            continue
        tri = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        p = on_triangles(poly, pressure, tri)
        tau = on_triangles(poly, shear_name, tri)
        if p is None or tau is None:
            missing += 1
            continue
        xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)[tri]
        area_vec = 0.5 * np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        area = np.linalg.norm(area_vec, axis=1)
        corners.append(xyz)
        areas.append(normal_sign * area_vec)
        pressures.append(p)
        shears.append(tau * area[:, None])
        forces.append(-normal_sign * p[:, None] * area_vec + tau * area[:, None])

    if not corners:
        raise RuntimeError('No surface cells with "%s" and "%s" found. Select the Extract '
                           'Block that holds the car surfaces.' % (pressure, shear_name))
    xyz, force = np.concatenate(corners), np.concatenate(forces)
    shear, area_vec = np.concatenate(shears), np.concatenate(areas)
    lift, drag = force[:, 2].sum(), flow_x * force[:, 0].sum()
    shear_drag = flow_x * shear[:, 0].sum()

    print('Forces from %d surface triangles' % len(xyz))
    print('  Total downforce: %.6g N (lift %.6g N)' % (-lift, lift))
    print('  Total drag: %.6g N (shear part %.6g N)' % (drag, shear_drag))
    if shear_drag < 0:
        print('  WARNING: shear drag is negative. Check FLOW_X and the sign of ' + shear_name + '.')
    if np.median(np.concatenate(pressures)) > 5e4:
        print('  WARNING: pressure looks absolute, not gauge. Subtract the reference pressure.')
    centre = xyz.mean(axis=(0, 1))
    if ((xyz.mean(axis=1) - centre) * area_vec).sum() < 0:
        print('  WARNING: normals seem to point into the car. Check NORMALS_POINT_OUT.')
    if missing:
        print('  WARNING: skipped %d block(s) without both arrays.' % missing)
    if volume:
        print('  WARNING: skipped %d volume block(s).' % volume)
    return xyz, force


def polygon_area(poly):
    fan = poly[:, 1:] - poly[:, :1]
    return 0.5 * np.linalg.norm(np.cross(fan[:, :-1], fan[:, 1:]).sum(axis=1), axis=1)


def clip(poly, axis, plane, sign):
    """Cut convex polygons (n, k, 3) at one plane each, keeping sign*(x - plane) >= 0.

    Polygons with fewer than k corners repeat their last one, which adds no area.
    """
    n, k = poly.shape[:2]
    d = sign * (poly[:, :, axis] - plane[:, None])
    after, d_after = np.roll(poly, -1, axis=1), np.roll(d, -1, axis=1)
    keep = d >= 0
    cross = keep != (d_after >= 0)
    t = np.where(cross, d / np.where(cross, d - d_after, 1.0), 0.0)
    slots = np.empty((n, 2 * k, 3))
    slots[:, 0::2] = poly
    slots[:, 1::2] = poly + t[:, :, None] * (after - poly)
    used = np.empty((n, 2 * k), bool)
    used[:, 0::2], used[:, 1::2] = keep, cross
    size = used.sum(axis=1)
    order = np.argsort(~used, axis=1, kind='stable')[:, :max(3, size.max())]
    order = np.where(np.arange(order.shape[1]) < size[:, None], order,
                     order[np.arange(n), np.maximum(size - 1, 0)][:, None])
    out = slots[np.arange(n)[:, None], order]
    out[size == 0] = 0.0
    return out


def split(poly, owner, axis, low, width, bins):
    """Cut every polygon at the bin edges it crosses. Returns pieces, owner, bin."""
    x = poly[:, :, axis]
    first = np.clip(np.floor((x.min(axis=1) - low) / width).astype(int), 0, bins - 1)
    last = np.clip(np.floor((x.max(axis=1) - low) / width).astype(int), 0, bins - 1)
    count = last - first + 1
    whole, cut = count == 1, np.flatnonzero(count > 1)
    yield poly[whole], owner[whole], first[whole], whole
    if len(cut) == 0:
        return
    source = np.repeat(cut, count[cut])
    index = (np.arange(len(source)) - np.repeat(np.cumsum(count[cut]) - count[cut], count[cut])
             + first[source])
    # The outermost cuts are left out so that nothing is lost to rounding there
    lower = np.where(index == first[source], -np.inf, low + index * width)
    upper = np.where(index == last[source], np.inf, low + (index + 1) * width)
    pieces = poly[source]
    for plane, sign in ((lower, 1), (upper, -1)):
        plane = np.where(np.isinf(plane), low - sign * 1e6 * bins * width, plane)
        pieces = clip(pieces, axis, plane, sign)
    yield pieces, owner[source], index, source


def bin_forces(xyz, value, low, high, bins):
    """Sum of value in each (x, y) bin, and the surface area in it."""
    nx, ny = bins
    width = (high - low) / bins
    total, covered = np.zeros(nx * ny), np.zeros(nx * ny)
    for start in range(0, len(xyz), 100000):
        poly, f = xyz[start:start + 100000], value[start:start + 100000]
        full = polygon_area(poly)
        good = full > 0
        poly, f, full = poly[good], f[good], full[good]
        for strips, owner, ix, _ in split(poly, np.arange(len(poly)), 0, low[0], width[0], nx):
            if len(strips) == 0:
                continue
            for pieces, tri, iy, kept in split(strips, owner, 1, low[1], width[1], ny):
                if len(pieces) == 0:
                    continue
                area = polygon_area(pieces)
                cell = ix[kept] * ny + iy
                total += np.bincount(cell, f[tri] * area / full[tri], nx * ny)
                covered += np.bincount(cell, area, nx * ny)
    return total.reshape(nx, ny), covered.reshape(nx, ny)


def grid_mesh(output, x, y, z, keep=None):
    """Quads on an x by y grid, with heights z[i, j]; keep picks the cells."""
    nx, ny = len(x), len(y)
    xyz = np.column_stack((np.repeat(x, ny), np.tile(y, nx), z.ravel()))
    corner = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)).ravel()
    if keep is not None:
        corner = corner[keep.ravel()]
    quads = np.column_stack((corner, corner + ny, corner + ny + 1, corner + 1))
    points, cells = vtkPoints(), vtkCellArray()
    points.SetData(numpy_to_vtk(xyz, deep=1))
    cells.SetData(4, numpy_to_vtkIdTypeArray(quads.astype(np.int64).ravel(), deep=1))
    output.SetPoints(points)
    output.SetPolys(cells)


def named(values, name):
    array = numpy_to_vtk(np.asarray(values, float), deep=1)
    array.SetName(name)
    return array


def draw_frame(output, low, high, level):
    """The bounding box of the parts, carried up or down to the level of the plot."""
    bottom, top = min(low[2], level), max(high[2], level)
    corners = [(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])]
    points, lines = vtkPoints(), vtkCellArray()
    for z in (bottom, top):
        for x, y in corners:
            points.InsertNextPoint(x, y, z)
    for i in range(4):
        for a, b in ((i, (i + 1) % 4), (i + 4, (i + 1) % 4 + 4), (i, i + 4)):
            lines.InsertNextCell(2)
            lines.InsertCellPoint(a)
            lines.InsertCellPoint(b)
    output.SetPoints(points)
    output.SetLines(lines)


@smproxy.filter(name='ForceSurfacePlot', label='Force Surface Plot')
@smproperty.xml('<OutputPort name="Plot" index="0"/><OutputPort name="Frame" index="1"/>')
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class ForceSurfacePlot(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=2, outputType='vtkPolyData')
        self.quantity, self.x_bins, self.y_bins = 0, 100, 50
        self.colormap, self.custom, self.limits = 0, 0, (-500.0, 500.0)
        self.height, self.gap = 0.2, 0.1
        self.flow_x, self.normal_sign = 1, 1
        self.pressure, self.shear = 'pressure', 'wall_shear_stress'

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    # Shown in the Properties panel
    @smproperty.xml("""
        <IntVectorProperty name="Quantity" command="SetQuantity"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Downforce"/>
            <Entry value="1" text="Lift"/>
            <Entry value="2" text="Drag"/>
          </EnumerationDomain>
        </IntVectorProperty>""")
    def SetQuantity(self, value):
        self._set('quantity', value)

    @smproperty.intvector(name='XBins', label='X Bins', default_values=100)
    @smdomain.intrange(min=2, max=500)
    def SetXBins(self, value):
        self._set('x_bins', max(1, value))

    @smproperty.intvector(name='YBins', label='Y Bins', default_values=50)
    @smdomain.intrange(min=2, max=500)
    def SetYBins(self, value):
        self._set('y_bins', max(1, value))

    @smproperty.xml("""
        <IntVectorProperty name="Colormap" command="SetColormap"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Cool to Warm"/>
            <Entry value="1" text="Viridis"/>
            <Entry value="2" text="Plasma"/>
            <Entry value="3" text="Turbo"/>
            <Entry value="4" text="Jet"/>
            <Entry value="5" text="Rainbow Uniform"/>
            <Entry value="6" text="Black-Body Radiation"/>
            <Entry value="7" text="Grayscale"/>
          </EnumerationDomain>
        </IntVectorProperty>""")
    def SetColormap(self, value):
        self._set('colormap', value)

    @smproperty.xml("""
        <IntVectorProperty name="UseCustomColorRange" label="Use Custom Color Range"
                           command="SetUseCustomColorRange"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>""")
    def SetUseCustomColorRange(self, value):
        self._set('custom', value)

    @smproperty.doublevector(name='CustomColorRange', label='Custom Color Range',
                             default_values=[-500.0, 500.0])
    def SetCustomColorRange(self, low, high):
        self._set('limits', (low, high))

    @smproperty.doublevector(name='SurfaceHeight', label='Surface Height', default_values=0.2)
    @smdomain.doublerange(min=0.0, max=1.0)
    def SetSurfaceHeight(self, value):
        self._set('height', value)

    @smproperty.doublevector(name='Gap', default_values=0.1)
    @smdomain.doublerange(min=0.0, max=1.0)
    def SetGap(self, value):
        self._set('gap', value)

    # Set by the macro
    @smproperty.intvector(name='FlowX', default_values=1, panel_visibility='never')
    def SetFlowX(self, value):
        self._set('flow_x', value)

    @smproperty.intvector(name='NormalSign', default_values=1, panel_visibility='never')
    def SetNormalSign(self, value):
        self._set('normal_sign', value)

    @smproperty.stringvector(name='PressureName', default_values='pressure',
                             panel_visibility='never')
    def SetPressureName(self, value):
        self._set('pressure', value)

    @smproperty.stringvector(name='ShearName', default_values='wall_shear_stress',
                             panel_visibility='never')
    def SetShearName(self, value):
        self._set('shear', value)

    def RequestData(self, request, inputs, outputs):
        if self.custom and self.limits[1] <= self.limits[0]:
            raise RuntimeError('Custom color range: the maximum must be above the minimum.')
        xyz, force = triangle_forces(vtkDataObject.GetData(inputs[0], 0), self.pressure,
                                     self.shear, self.flow_x, self.normal_sign)
        value = (-force[:, 2], force[:, 2], self.flow_x * force[:, 0])[self.quantity]
        low, high = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
        size = high[:2] - low[:2]
        if size.min() <= 0:
            raise RuntimeError('The selected parts have no width in X or Y.')
        bins = np.array([self.x_bins, self.y_bins])
        total, covered = bin_forces(xyz, value, low[:2], high[:2], bins)
        density = total / np.prod(size / bins)

        # Colors are centered on zero unless a custom range is set
        largest = np.abs(density).max() or 1.0
        limits = self.limits if self.custom else (-largest, largest)
        plot = vtkPolyData.GetData(outputs, 0)
        # Corners at the bin centers, plus a rim that reaches the edge of the box
        x, y = (np.concatenate(([low[i]], low[i] + (np.arange(bins[i]) + 0.5) * size[i] / bins[i],
                                [high[i]])) for i in (0, 1))
        values = np.pad(density, 1, mode='edge')
        z = values / max(abs(limits[0]), abs(limits[1])) * self.height * size.max()
        level = high[2] + self.gap - min(0.0, z.min())
        grid_mesh(plot, x, y, level + z)
        plot.GetPointData().SetScalars(named(values.ravel(), 'ARRAY_NAME'))
        plot.GetFieldData().AddArray(named([value.sum()], 'Total force'))
        plot.GetFieldData().AddArray(named(limits, 'Color limits'))
        draw_frame(vtkPolyData.GetData(outputs, 1), low, high, level)
        print('  Showing %s in %d x %d bins of %.3g x %.3g'
              % (QUANTITIES[self.quantity].lower(), *bins, *(size / bins)))
        return 1
'''.replace('ARRAY_NAME', ARRAY)


def load_filter():
    if not hasattr(paraview.simple, 'ForceSurfacePlot'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'force_surface_plot.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def make_plot(source):
    plot = paraview.simple.ForceSurfacePlot(registrationName='Force surface', Input=source)
    plot.Quantity = QUANTITY
    plot.XBins, plot.YBins = X_BINS, Y_BINS
    plot.Colormap = COLORMAP
    plot.FlowX = FLOW_X
    plot.NormalSign = 1 if NORMALS_POINT_OUT else -1
    plot.PressureName = PRESSURE
    plot.ShearName = SHEAR
    plot.UpdatePipeline()
    if plot.GetDataInformation().GetNumberOfPoints() == 0:
        Delete(plot)
        raise RuntimeError('No forces were computed. See the message above.')
    return plot


def apply_colormap(colors, name):
    """Apply a preset. Some have a longer name in ParaView 5."""
    presets = paraview.servermanager.vtkSMTransferFunctionPresets
    presets = presets.GetInstance() if hasattr(presets, 'GetInstance') else presets()
    if not presets.HasPreset(name):
        name += ' (matplotlib)'
    colors.ApplyPreset(name, True)


def follow_settings(view, plot, shown):
    """Keep the colors and legend in step with the settings, now and after each Apply."""
    colors = GetColorTransferFunction(ARRAY, shown, separate=True)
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
        if info.GetArrayInformation('Total force') is None:
            return
        total = info.GetArrayInformation('Total force').GetComponentRange(0)[0]
        limits = info.GetArrayInformation('Color limits').GetComponentRange(0)
        if last.get('colormap') != setting('Colormap'):
            last['colormap'] = setting('Colormap')
            apply_colormap(colors, COLORMAPS[last['colormap']])
        if last.get('limits') != limits:
            last['limits'] = limits
            colors.RescaleTransferFunction(*limits)
        quantity = ('Downforce', 'Lift', 'Drag')[setting('Quantity')]
        legend.Title = '%s per plan area [N/m\u00b2], total %.4g N' % (quantity, total)
        legend.ComponentTitle = ''

    refresh()
    plot.SMProxy.AddObserver('UpdateEvent', refresh)


def aim_camera(view, frame):
    """Look at the car from above, in front and to its left. Dragging rotates."""
    b = frame.GetBounds()
    middle = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
    size = max(b[2 * i + 1] - b[2 * i] for i in range(3))
    offset, up = (-FLOW_X * 1.3, -FLOW_X * 1.6, 1.1), [0.0, 0.0, 1.0]
    view.CameraFocalPoint = middle
    view.CameraPosition = [m + size * o for m, o in zip(middle, offset)]
    view.CameraViewUp = up
    view.CameraParallelProjection = 1
    ResetCamera(view)
    view.CenterOfRotation = middle
    # Leave room for the legend at the bottom
    view.CameraFocalPoint = [middle[0], middle[1], middle[2] - 0.12 * size]
    view.CameraPosition = [m + size * o for m, o in zip(view.CameraFocalPoint, offset)]


def show_with_car(source, plot):
    layout = CreateLayout(name='Force surface')
    view = CreateView('RenderView')
    if GetLayout(view) is not None:
        GetLayout(view).RemoveView(view)
    layout.AssignView(0, view)
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = 'Single Color'
    view.Background = [1.0, 1.0, 1.0]
    view.InteractionMode = '3D'
    view.OrientationAxesLabelColor = [0.15, 0.15, 0.15]

    car = Show(source, view)
    car.Representation = 'Surface'
    ColorBy(car, ('POINTS', ''))
    car.AmbientColor = car.DiffuseColor = [0.7, 0.72, 0.75]

    shown = Show(OutputPort(plot, 0), view)
    shown.Representation = 'Surface'
    ColorBy(shown, ('POINTS', ARRAY), separate=True)
    shown.Ambient, shown.Diffuse, shown.Specular = 0.35, 0.65, 0.0
    shown.SetScalarBarVisibility(view, True)
    follow_settings(view, plot, shown)

    frame = Show(OutputPort(plot, 1), view)
    frame.Representation = 'Wireframe'
    ColorBy(frame, ('POINTS', ''))
    frame.AmbientColor = frame.DiffuseColor = [0.6, 0.6, 0.6]
    axes = frame.DataAxesGrid
    axes.GridAxesVisibility = 1
    axes.ShowGrid = 0
    axes.XTitle, axes.YTitle, axes.ZTitle = 'X [m]', 'Y [m]', 'Z [m]'
    for part in ('XTitle', 'YTitle', 'ZTitle', 'XLabel', 'YLabel', 'ZLabel', 'Grid'):
        setattr(axes, part + 'Color', [0.3, 0.3, 0.3])

    Render(view)
    aim_camera(view, OutputPort(plot, 1).GetDataInformation())
    Render(view)
    return view


def main():
    load_filter()
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    plot = make_plot(source)
    view = show_with_car(source, plot)
    SetActiveView(view)                    # brings its layout to the front
    SetActiveSource(plot)                  # so its settings are on screen


main()
