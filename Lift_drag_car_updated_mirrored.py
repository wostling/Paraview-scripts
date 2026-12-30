# ParaView macro: lift and drag bins lined up with the car
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. It opens a layout showing the selected parts, with the lift
#      and drag bins drawn above them on the same axis. The bins are part of the
#      3D view, so they stay lined up when you zoom, pan or resize.
#   3. To change the chart, click "Lift and drag" in the Pipeline Browser. In the
#      Properties panel set these, then click Apply:
#        Direction     along X (car seen from the side) or along Y
#        Y View        for Y, look at the car from the Back or the Front
#        Bins          how many
#        Custom Range  optional, keeps the axis the same between designs
#   The numbers behind the chart are in its second output, "Table". Open that in a
#   SpreadSheet View to read or export them.
#   Totals and warnings are printed to View > Output Messages (or the Python
#   Shell). The charts also update when you change the Extract Block.
#   Before loading a saved state file that uses these charts, run this macro
#   once so that ParaView knows the filter. An error about selecting the
#   Extract Block is fine at that point. In a loaded state the view does not turn
#   by itself when you change Direction or Y View; run the macro again for that.
#
# Axes: +X rearward, +Z up, +Y to the driver's right.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   Each surface triangle's force is split between the bins it crosses, in
#   proportion to the area inside each bin. No force is lost or counted twice,
#   and bins may be narrower than the mesh cells.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------- settings for new charts ---
PRESSURE = 'pressure'              # scalar, gauge pressure
SHEAR    = 'wall_shear_stress'     # vector

DIRECTION = 'Y'                    # starting direction: 'X' or 'Y'
Y_VIEW = 'Back'                    # starting view for Y: 'Back' or 'Front'
BINS = 150                         # starting number of bins

FLOW_X = 1                         # +1: air flows toward +X (nose points to -X)
                                   # -1: air flows toward -X (nose points to +X)
NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

# The filter behind the charts. The macro hands it to ParaView as a plugin,
# which is what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import math

import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkDataObject, vtkPolyData,
                                           vtkTable)
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.vtkRenderingFreeType import vtkVectorText
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk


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


def distribute(data, table, axis, bins, limits, pressure, shear_name,
               flow_x, normal_sign):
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
    drag, lift = flow_x * force[:, 0], force[:, 2]

    # Split every triangle between the bins it crosses. below() is the fraction of
    # a triangle's area on the low side of a plane; a, b, c are its sorted corners.
    s = np.sort(xyz[:, :, axis], axis=1)
    lo, hi = limits if limits else (s[:, 0].min(), s[:, 2].max())
    width = (hi - lo) / bins
    first = np.floor((s[:, 0] - lo) / width).astype(int)
    last = np.maximum(np.floor((s[:, 2] - lo) / width).astype(int), first)
    count = last - first + 1
    owner = np.repeat(np.arange(len(s)), count)
    index = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[owner]
    a, b, c = s[owner].T

    def below(plane):
        with np.errstate(divide='ignore', invalid='ignore'):
            rising = (plane - a) ** 2 / ((b - a) * (c - a))
            falling = 1 - (c - plane) ** 2 / ((c - b) * (c - a))
        return np.where(plane <= a, 0.0, np.where(plane >= c, 1.0,
                        np.where(plane < b, rising, falling)))

    share = below(lo + (index + 1) * width) - below(lo + index * width)
    share[count[owner] == 1] = 1.0           # whole triangle in one bin
    if not limits:
        index = np.clip(index, 0, bins - 1)  # faces lying exactly on the end planes
    inside = (index >= 0) & (index < bins)

    def per_length(f):
        return np.bincount(index[inside], (f[owner] * share)[inside], bins) / width

    lift_m, drag_m = per_length(lift), per_length(drag)
    for name, values in (('XY'[axis], lo + (np.arange(bins) + 0.5) * width),
                         ('Lift per m', lift_m), ('Drag per m', drag_m)):
        column = numpy_to_vtk(values, deep=1)
        column.SetName(name)
        table.AddColumn(column)

    print('Lift and drag from %d surface triangles' % len(s))
    print('  Total lift: %.6g N (negative = downforce)' % lift.sum())
    print('  Total drag: %.6g N (shear part %.6g N)'
          % (drag.sum(), flow_x * shear[:, 0].sum()))
    if flow_x * shear[:, 0].sum() < 0:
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
    bounds = np.array([xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))])
    return (lo + np.arange(bins + 1) * width, lift_m, drag_m,
            lift.sum(), drag.sum(), bounds)


INK, GRID = (40, 40, 40), (205, 205, 205)
LIFT, DRAG = (37, 125, 224), (244, 114, 48)


class Drawing:
    """Collects flat coloured shapes in the plane of the chart.

    u runs to the right on screen, v is the height, and a higher layer is drawn
    closer to the camera. toward is the side the camera is on: -1 or +1 along Y
    for the X chart, along X for the Y chart.
    """

    def __init__(self, axis, toward, bounds, size):
        # The chart plane sits just past the far side of the car
        self.axis, self.toward = axis, toward
        self.flip = -1 if axis == 1 and toward < 0 else 1     # u = -Y seen from -X
        side = 1 - axis
        self.step = self.toward * 0.002 * size
        self.far = (bounds[0] if self.toward > 0 else bounds[1])[side] - 10 * self.step
        self.points, self.count = [], 0
        self.lines, self.polys = vtkCellArray(), vtkCellArray()
        self.line_colors, self.poly_colors = [], []

    def add(self, uv, cells, color, layer, lines=False):
        uv = np.asarray(uv, float)
        xyz = np.empty((len(uv), 3))
        xyz[:, self.axis], xyz[:, 2] = self.flip * uv[:, 0], uv[:, 1]
        xyz[:, 1 - self.axis] = self.far + layer * self.step
        target = self.lines if lines else self.polys
        for cell in cells:
            target.InsertNextCell(len(cell))
            for i in cell:
                target.InsertCellPoint(self.count + int(i))
            (self.line_colors if lines else self.poly_colors).append(color)
        self.points.append(xyz)
        self.count += len(uv)

    def line(self, u0, v0, u1, v1, color, layer):
        self.add([(u0, v0), (u1, v1)], [(0, 1)], color, layer, lines=True)

    def box(self, u0, v0, u1, v1, color, layer):
        self.add([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], [(0, 1, 2, 3)], color, layer)

    def text(self, text, u, v, height, align=0.5, vertical=False):
        """Text centred on v; align 0, 0.5, 1 puts its left, middle, right on u."""
        source = vtkVectorText()
        source.SetText(text)
        source.Update()
        shape = source.GetOutput()
        uv = vtk_to_numpy(shape.GetPoints().GetData())[:, :2] * height
        left, right = uv[:, 0].min(), uv[:, 0].max()
        uv = uv - [left + align * (right - left), 0.5 * height]
        if vertical:
            uv = np.column_stack((-uv[:, 1], uv[:, 0]))
        cells = vtk_to_numpy(shape.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        self.add(uv + [u, v], cells, INK, 5)
        return right - left

    def finish(self, output):
        points = vtkPoints()
        points.SetData(numpy_to_vtk(np.concatenate(self.points), deep=1))
        output.SetPoints(points)
        output.SetLines(self.lines)
        output.SetPolys(self.polys)
        colors = numpy_to_vtk(np.array(self.line_colors + self.poly_colors, np.uint8), deep=1)
        colors.SetName('Chart colors')
        output.GetCellData().AddArray(colors)


def tick_values(low, high, about):
    raw = (high - low) / about
    power = 10.0 ** math.floor(math.log10(raw))
    step = power * min((m for m in (1, 2, 5, 10) if m * power >= raw * 0.999), default=10)
    first, last = math.ceil(low / step - 1e-6), math.floor(high / step + 1e-6)
    return [i * step for i in range(first, last + 1)], step


def draw_chart(output, axis, edges, lift, drag, total_lift, total_drag, bounds,
               flow_x, from_front):
    size = edges[-1] - edges[0]
    toward = -1 if axis == 0 else (-flow_x if from_front else flow_x)
    art = Drawing(axis, toward, bounds, size)
    if art.flip < 0:                             # mirror the chart with the car
        edges, lift, drag = -edges[::-1], lift[::-1], drag[::-1]
    lo, hi = edges[0], edges[-1]
    letter, height = 0.022 * size, 0.4 * size
    floor, roof = bounds[0][2], bounds[1][2]
    base = roof + 6 * letter                     # bottom of the plot area
    low = min(0.0, lift.min(), drag.min())
    high = max(0.0, lift.max(), drag.max())
    if high == low:
        high = low + 1.0
    step = tick_values(low, high, 7)[1]
    low, high = math.floor(low / step) * step, math.ceil(high / step) * step
    v = lambda force: base + (np.asarray(force) - low) / (high - low) * height

    # Grid. The vertical lines carry on down behind the car.
    for force in tick_values(low, high, 7)[0]:
        art.line(lo, v(force), hi, v(force), INK if force == 0 else GRID, 3 if force == 0 else 0)
        art.text('%g' % force, lo - 0.6 * letter, v(force), letter, align=1)
    for place in tick_values(lo, hi, 12)[0]:
        art.line(place, floor, place, base - 4.6 * letter, GRID, 0)
        art.line(place, base, place, base + height, GRID, 0)
        art.text('%g' % (round(art.flip * place, 9) + 0.0), place, base - 1.1 * letter, letter)
    art.line(lo, base, lo, base + height, INK, 3)
    art.line(lo, base, hi, base, INK, 3)

    # Bins: a light bar from zero with a solid outline along its top
    half = 0.0012 * size
    for layer, values, color in ((1, lift, LIFT), (2, drag, DRAG)):
        tint = tuple(int(255 - 0.3 * (255 - c)) for c in color)
        for i, value in enumerate(values):
            art.box(edges[i], v(0), edges[i + 1], v(value), tint, layer)
            art.box(edges[i] - half, v(value) - half, edges[i + 1] + half, v(value) + half,
                    color, 4)
        ends = np.concatenate(([0.0], values, [0.0]))
        for i, edge in enumerate(edges):
            a, b = sorted((float(v(ends[i])), float(v(ends[i + 1]))))
            art.box(edge - half, a, edge + half, b, color, 4)

    # Titles and legend
    if axis == 0:
        title = 'X [m], front of car on the ' + ('left' if flow_x > 0 else 'right')
    elif from_front:
        title = 'Y [m], front view, right side of car on the left'
    else:
        title = 'Y [m], back view, right side of car on the right'
    art.text(title, 0.5 * (lo + hi), base - 3.2 * letter, 1.1 * letter)
    art.text('Force per length [N/m]', lo - 6.5 * letter, base + 0.5 * height, 1.1 * letter,
             vertical=True)
    u, top = lo, base + height + 1.8 * letter
    for color, label in ((LIFT, 'Total lift: %.4g N (negative = downforce)' % total_lift),
                         (DRAG, 'Total drag: %.4g N' % total_drag)):
        art.box(u, top - 0.4 * letter, u + 1.6 * letter, top + 0.4 * letter, color, 4)
        u += 2.2 * letter
        u += art.text(label, u, top, letter, align=0) + 2.5 * letter
    art.finish(output)


@smproxy.filter(name='LiftDragPlot', label='Lift Drag Plot')
@smproperty.xml('<OutputPort name="Chart" index="0"/><OutputPort name="Table" index="1"/>')
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class LiftDragPlot(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=2, outputType='vtkPolyData')
        self.bins, self.from_front = 150, 0
        self.custom, self.limits = 0, (-1.0, 1.0)
        self.axis, self.flow_x, self.normal_sign = 1, 1, 1
        self.pressure, self.shear = 'pressure', 'wall_shear_stress'

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def FillOutputPortInformation(self, port, info):
        info.Set(vtkDataObject.DATA_TYPE_NAME(), 'vtkPolyData' if port == 0 else 'vtkTable')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    # Shown in the Properties panel
    @smproperty.xml("""
        <IntVectorProperty name="Direction" command="SetDirection"
                           number_of_elements="1" default_values="1">
          <EnumerationDomain name="enum">
            <Entry value="0" text="X"/>
            <Entry value="1" text="Y"/>
          </EnumerationDomain>
        </IntVectorProperty>""")
    def SetDirection(self, value):
        self._set('axis', value)

    @smproperty.xml("""
        <IntVectorProperty name="YView" label="Y View" command="SetYView"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Back"/>
            <Entry value="1" text="Front"/>
          </EnumerationDomain>
        </IntVectorProperty>""")
    def SetYView(self, value):
        self._set('from_front', value)

    @smproperty.intvector(name='Bins', default_values=150)
    @smdomain.intrange(min=5, max=500)
    def SetBins(self, value):
        self._set('bins', max(1, value))

    @smproperty.xml("""
        <IntVectorProperty name="UseCustomRange" label="Use Custom Range"
                           command="SetUseCustomRange"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
        </IntVectorProperty>""")
    def SetUseCustomRange(self, value):
        self._set('custom', value)

    @smproperty.doublevector(name='CustomRange', label='Custom Range',
                             default_values=[-1.0, 1.0])
    def SetCustomRange(self, low, high):
        self._set('limits', (low, high))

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
        limits = self.limits if self.custom else None
        if limits and limits[1] <= limits[0]:
            raise RuntimeError('Custom range: the maximum must be above the minimum.')
        # Port 0 is the drawing, port 1 the numbers behind it
        result = distribute(vtkDataObject.GetData(inputs[0], 0), vtkTable.GetData(outputs, 1),
                            self.axis, self.bins, limits, self.pressure, self.shear,
                            self.flow_x, self.normal_sign)
        draw_chart(vtkPolyData.GetData(outputs, 0), self.axis, *result, self.flow_x,
                   self.from_front)
        return 1
'''


def load_filter():
    if not hasattr(paraview.simple, 'LiftDragPlot'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'lift_drag_plot.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def make_chart(source):
    chart = paraview.simple.LiftDragPlot(registrationName='Lift and drag', Input=source)
    chart.Direction = DIRECTION
    chart.YView = Y_VIEW
    chart.Bins = BINS
    chart.FlowX = FLOW_X
    chart.NormalSign = 1 if NORMALS_POINT_OUT else -1
    chart.PressureName = PRESSURE
    chart.ShearName = SHEAR
    chart.UpdatePipeline()
    if chart.GetDataInformation().GetNumberOfPoints() == 0:
        Delete(chart)
        raise RuntimeError('No distribution was computed. See the message above.')
    return chart


def direction(chart):
    """The chart's axis (0 = X, 1 = Y) and the side the camera belongs on."""
    axis, front = (chart.SMProxy.GetProperty(name).GetElement(0)
                   for name in ('Direction', 'YView'))
    return axis, -1 if axis == 0 else (-FLOW_X if front else FLOW_X)


def aim_camera(view, source, chart):
    """Look straight at the chart, without perspective, and fill the view."""
    axis, side = direction(chart)
    a = chart.GetDataInformation().GetBounds()
    b = source.GetDataInformation().GetBounds()
    low = [min(a[2 * i], b[2 * i]) for i in range(3)]
    high = [max(a[2 * i + 1], b[2 * i + 1]) for i in range(3)]
    middle = [(p + q) / 2 for p, q in zip(low, high)]
    extent = [q - p for p, q in zip(low, high)]
    position = list(middle)
    position[1 - axis] += side * 3 * max(extent)
    width, height = view.ViewSize
    view.CameraParallelProjection = 1
    view.CameraFocalPoint = middle
    view.CameraPosition = position
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelScale = 0.52 * max(extent[2], extent[axis] * height / width)


def show_with_car(source, chart):
    layout = CreateLayout(name='Lift and drag')
    view = CreateView('RenderView')
    if GetLayout(view) is not None:
        GetLayout(view).RemoveView(view)
    layout.AssignView(0, view)
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = 'Single Color'
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0
    view.InteractionMode = '2D'            # drag pans; the car cannot be rotated

    car = Show(source, view)
    ColorBy(car, ('POINTS', PRESSURE))
    car.SetScalarBarVisibility(view, False)

    drawing = Show(OutputPort(chart, 0), view)
    drawing.Representation = 'Surface'
    ColorBy(drawing, ('CELLS', 'Chart colors'))
    drawing.MapScalars = 0                 # use the colours as they are
    drawing.SetScalarBarVisibility(view, False)
    drawing.Ambient, drawing.Diffuse, drawing.Specular = 1.0, 0.0, 0.0

    Render(view)
    aim_camera(view, source, chart)
    Render(view)
    return view


def turn_with_direction(view, source, chart):
    """Turn the car to match whenever Direction or Y View is changed and applied."""
    shown = [direction(chart)]

    def on_change(*_):
        if direction(chart) != shown[0]:
            shown[0] = direction(chart)
            chart.UpdatePipeline()
            aim_camera(view, source, chart)

    chart.SMProxy.AddObserver('UpdateEvent', on_change)


def main():
    load_filter()
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    chart = make_chart(source)
    view = show_with_car(source, chart)
    turn_with_direction(view, source, chart)
    SetActiveSource(chart)                 # so its settings are on screen


main()
