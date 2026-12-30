# ParaView macro: center of pressure line and total force
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. It opens a layout with the car and, drawn through it:
#        blue line     the line of action: the center of pressure at every height
#        red arrow     the total force, lying on that line
#        black ball    the center of pressure at the height you chose
#        gray outline  the horizontal plane at that height
#   3. Click "Center of pressure" in the Pipeline Browser. In the Properties panel
#      set these, then click Apply:
#        Z Height      the Z coordinate where you want the center of pressure.
#                      Use the ground for aero balance.
#        Arrow Scale   arrow length for each 100 N, in the units of the mesh.
#                      The same scale on two designs makes their arrows comparable.
#   The numbers are in the corner of the view, in View > Output Messages, and in the
#   second output, "Table", which a SpreadSheet View can show and export.
#   Everything updates when the Extract Block changes.
#   Before loading a saved state file that uses this, run the macro once so that
#   ParaView knows the filter.
#
# Axes: +X rearward, +Z up, +Y to the driver's right. Mesh in meters, forces in N.
# X, Y and Z are mesh coordinates. If the mesh origin is on the ground below the
# front axle, X at Z = 0 is the distance behind the front axle.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   F = total force, M = sum of position x force, about the mesh origin
#   At height z, the center of pressure is the point where the total force alone
#   gives the same pitch and roll moments as the real pressure and shear:
#       X = (z * Fx - My) / Fz        Y = (z * Fy + Mx) / Fz
#   Changing z moves this point along the direction of F, which is why it is a line.
#   The line has a direction but no size, so the arrow adds the size of the force.
#   A yaw moment about the line can be left over that no choice of point removes.
#   It is near zero for a symmetric car running straight, and is listed below.
#   A half-car model gives the X of the full car, but not its Y.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------------------- settings -------
PRESSURE = 'pressure'              # scalar, gauge pressure
SHEAR    = 'wall_shear_stress'     # vector

Z_HEIGHT = 0.0                     # height of the center of pressure to report
ARROW_SCALE = 0.2                  # arrow length per 100 N
CAR_OPACITY = 0.35                 # lower shows the line better through the car

NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

# The filter behind the plot. The macro hands it to ParaView as a plugin,
# which is what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import re

import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain, smhint,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkDataObject, vtkPolyData, vtkTable
from vtkmodules.vtkFiltersCore import vtkAppendPolyData, vtkTriangleFilter, vtkTubeFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk

BLUE, RED, BLACK, GRAY = (30, 100, 200), (215, 50, 40), (20, 20, 20), (130, 130, 130)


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


def on_corners(poly, name, tri):
    """Value at each triangle's three corners, from point data or cell data."""
    a = poly.GetPointData().GetArray(name)
    if a is not None:
        return vtk_to_numpy(a).astype(float)[tri]
    a = poly.GetCellData().GetArray(name)
    return None if a is None else np.stack([vtk_to_numpy(a).astype(float)] * 3, axis=1)


def integrate(data, pressure, shear, normal_sign):
    """Total force, moment about the mesh origin, and bounds of every surface in data."""
    force, moment = np.zeros(3), np.zeros(3)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    used = missing = volume = 0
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
        p, tau = on_corners(poly, pressure, tri), on_corners(poly, shear, tri)
        if p is None or tau is None:
            missing += 1
            continue
        used += 1
        xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)[tri]
        low = np.minimum(low, xyz.min(axis=(0, 1)))
        high = np.maximum(high, xyz.max(axis=(0, 1)))
        area_vec = 0.5 * np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        area = np.linalg.norm(area_vec, axis=1)
        # A third of the triangle's force acts at the middle of each edge. This is
        # exact for the moment when pressure and shear vary linearly between corners.
        for i, j in ((0, 1), (1, 2), (2, 0)):
            f = (-normal_sign * 0.5 * (p[:, i] + p[:, j])[:, None] * area_vec
                 + 0.5 * (tau[:, i] + tau[:, j]) * area[:, None]) / 3
            force += f.sum(axis=0)
            moment += np.cross(0.5 * (xyz[:, i] + xyz[:, j]), f).sum(axis=0)

    if not used:
        raise RuntimeError('No surface cells with "%s" and "%s" found. Select the Extract '
                           'Block that holds the car surfaces.' % (pressure, shear))
    if missing:
        print('Center of pressure WARNING: skipped %d block(s) without both arrays.' % missing)
    if volume:
        print('Center of pressure WARNING: skipped %d volume block(s).' % volume)
    return force, moment, low, high


def tube(points, radius, color, tip_radius=None):
    """A round bar through points. With tip_radius it narrows, which makes a cone."""
    line = vtkPolyData()
    pts, cells, sizes = vtkPoints(), vtkCellArray(), numpy_to_vtk(
        np.linspace(radius, radius if tip_radius is None else tip_radius, len(points)), deep=1)
    cells.InsertNextCell(len(points))
    for p in points:
        cells.InsertCellPoint(pts.InsertNextPoint(*p))
    line.SetPoints(pts)
    line.SetLines(cells)
    sizes.SetName('Radius')
    line.GetPointData().SetScalars(sizes)
    bar = vtkTubeFilter()
    bar.SetInputData(line)
    bar.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
    bar.SetNumberOfSides(24)
    bar.CappingOn()
    return painted(bar, color)


def painted(source, color):
    # Triangles, because a tube is made of strips
    triangles = vtkTriangleFilter()
    triangles.SetInputConnection(source.GetOutputPort())
    triangles.Update()
    poly = vtkPolyData()
    poly.SetPoints(triangles.GetOutput().GetPoints())
    poly.SetPolys(triangles.GetOutput().GetPolys())
    colors = vtkUnsignedCharArray()
    colors.SetName('Line colors')
    colors.SetNumberOfComponents(3)
    for _ in range(poly.GetNumberOfCells()):
        colors.InsertNextTuple3(*color)
    poly.GetCellData().AddArray(colors)
    return poly


def inside_box(point, direction, low, high):
    """Stretch of the line that is inside a box, as distances from point."""
    start, end = -np.inf, np.inf
    for p, d, a, b in zip(point, direction, low, high):
        if abs(d) < 1e-12:
            if not a <= p <= b:
                return None
            continue
        s, e = sorted(((a - p) / d, (b - p) / d))
        start, end = max(start, s), min(end, e)
    return (start, end) if start < end else None


def draw(output, cp, force, low, high, arrow_scale):
    size = (high - low).max()
    r = 0.004 * size
    down = force / np.linalg.norm(force) * (1 if force[2] < 0 else -1)
    length = np.linalg.norm(force) / 100 * arrow_scale

    # The arrow is above the ball: it ends there for downforce, starts there for lift
    far = cp - down * length
    tip, tail = (cp, far) if force[2] < 0 else (far, cp)
    head = min(0.3 * length, 0.09 * size)
    neck = tip + (tail - tip) / max(length, 1e-30) * head

    # The line runs through the box around the car, and always past the arrow
    reach = [-length - 0.1 * size, 0.1 * size]
    crossing = inside_box(cp, down, low - 0.15 * size, high + 0.15 * size)
    if crossing:
        reach = [min(reach[0], crossing[0]), max(reach[1], crossing[1])]

    z = cp[2]
    corners = [(low[0], low[1], z), (high[0], low[1], z), (high[0], high[1], z),
               (low[0], high[1], z), (low[0], low[1], z)]
    parts = [tube([cp + down * t for t in reach], r, BLUE)]
    parts += [tube(edge, 0.4 * r, GRAY) for edge in zip(corners, corners[1:])]
    if length > 0:
        parts += [tube([tail, neck], 2 * r, RED), tube([neck, tip], 5 * r, RED, 0.0)]
    ball = vtkSphereSource()
    ball.SetCenter(*cp)
    ball.SetRadius(3.5 * r)
    ball.SetThetaResolution(32)
    ball.SetPhiResolution(32)
    parts.append(painted(ball, BLACK))

    everything = vtkAppendPolyData()
    for part in parts:
        everything.AddInputData(part)
    everything.Update()
    output.ShallowCopy(everything.GetOutput())


@smproxy.filter(name='CenterOfPressureLine', label='Center Of Pressure Line')
@smproperty.xml("""<OutputPort name="Drawing" index="0"/><OutputPort name="Table" index="1"/>
                   <OutputPort name="Text" index="2"/>""")
@smhint.xml('<OutputPort index="2" name="Text" type="text"/>')
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class CenterOfPressureLine(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=3, outputType='vtkPolyData')
        self.z, self.arrow_scale, self.normal_sign = 0.0, 0.2, 1
        self.pressure, self.shear = 'pressure', 'wall_shear_stress'

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def FillOutputPortInformation(self, port, info):
        info.Set(vtkDataObject.DATA_TYPE_NAME(), 'vtkTable' if port else 'vtkPolyData')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    # Shown in the Properties panel
    @smproperty.doublevector(name='ZHeight', label='Z Height', default_values=0.0)
    def SetZHeight(self, value):
        self._set('z', value)

    @smproperty.doublevector(name='ArrowScale', label='Arrow Scale', default_values=0.2)
    def SetArrowScale(self, value):
        self._set('arrow_scale', max(value, 0.0))

    # Set by the macro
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
        F, M, low, high = integrate(vtkDataObject.GetData(inputs[0], 0), self.pressure,
                                    self.shear, self.normal_sign)
        total = np.linalg.norm(F)
        rows = [('Total force [N]', total), ('Downforce [N]', -F[2]), ('Drag [N]', F[0]),
                ('Side force, +Y [N]', F[1])]
        if abs(F[2]) <= 1e-6 * total or total == 0:
            text = ('There is no vertical force, so the line never crosses Z = %g.\n'
                    'The center of pressure is not defined.' % self.z)
        else:
            cp = np.array([(self.z * F[0] - M[1]) / F[2], (self.z * F[1] + M[0]) / F[2],
                           self.z])
            left_over = M[2] - np.cross(cp, F)[2]
            rows = [('Center of pressure X [m]', cp[0]), ('Center of pressure Y [m]', cp[1]),
                    ('Center of pressure Z [m]', cp[2])] + rows + [
                    ('X change per 100 mm up [mm]', 100 * F[0] / F[2]),
                    ('Yaw moment left over [N m]', left_over)]
            text = ('Center of pressure at Z = %.3f m\n  X = %.3f m,  Y = %.3f m\n'
                    'Total force: %.1f N\n  downforce %.1f N,  drag %.1f N,  side %.1f N\n'
                    'Going up 100 mm moves X by %+.1f mm'
                    % (cp[2], cp[0], cp[1], total, -F[2], F[0], F[1], 100 * F[0] / F[2]))
            if (cp[:2] < low[:2]).any() or (cp[:2] > high[:2]).any():
                text += '\nThis point is outside the selected parts'
            draw(vtkPolyData.GetData(outputs, 0), cp, F, low, high, self.arrow_scale)
        # Rounding can leave "-0.0"
        text = re.sub(r'-(0\.0+)(?![0-9])', r'\1', text)
        print('Center of pressure\n  ' + text.replace('\n', '\n  '))

        names = vtkStringArray()
        names.SetName('Quantity')
        for row in rows:
            names.InsertNextValue(row[0])
        values = numpy_to_vtk(np.array([row[1] for row in rows]), deep=1)
        values.SetName('Value')
        table = vtkTable.GetData(outputs, 1)
        table.AddColumn(names)
        table.AddColumn(values)
        shown = vtkStringArray()
        shown.SetName('Text')
        shown.InsertNextValue(text)
        vtkTable.GetData(outputs, 2).AddColumn(shown)
        return 1
'''


def load_filter():
    if not hasattr(paraview.simple, 'CenterOfPressureLine'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'center_of_pressure_line.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def make_line(source):
    line = paraview.simple.CenterOfPressureLine(registrationName='Center of pressure',
                                                Input=source)
    line.ZHeight = Z_HEIGHT
    line.ArrowScale = ARROW_SCALE
    line.NormalSign = 1 if NORMALS_POINT_OUT else -1
    line.PressureName = PRESSURE
    line.ShearName = SHEAR
    line.UpdatePipeline()
    if OutputPort(line, 1).GetDataInformation().GetNumberOfRows() == 0:
        Delete(line)
        raise RuntimeError('No forces were computed. See the message above.')
    return line


def show_with_car(source, line):
    layout = CreateLayout(name='Center of pressure')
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
    car.Opacity = CAR_OPACITY

    drawing = Show(OutputPort(line, 0), view)
    drawing.Representation = 'Surface'
    ColorBy(drawing, ('CELLS', 'Line colors'))
    drawing.MapScalars = 0                 # use the colors as they are
    drawing.SetScalarBarVisibility(view, False)
    drawing.Ambient, drawing.Diffuse, drawing.Specular = 0.5, 0.5, 0.0

    text = Show(OutputPort(line, 2), view)
    text.WindowLocation = 'Upper Left Corner'
    text.Justification = 'Left'
    text.FontSize = 16
    text.Color = [0.1, 0.1, 0.1]

    # Side view from the driver's left, nose to the left. Dragging rotates it.
    b = source.GetDataInformation().GetBounds()
    middle = [(b[2 * i] + b[2 * i + 1]) / 2 for i in range(3)]
    size = max(b[2 * i + 1] - b[2 * i] for i in range(3))
    view.CameraParallelProjection = 1
    view.CameraFocalPoint = [middle[0], middle[1], middle[2] + 0.12 * size]
    view.CameraPosition = [middle[0], middle[1] - 3 * size, middle[2] + 0.12 * size]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    width, height = view.ViewSize
    view.CameraParallelScale = max(0.6 * size * height / width, 0.45 * size)
    view.CenterOfRotation = middle
    Render(view)
    return view


def main():
    load_filter()
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    line = make_line(source)
    view = show_with_car(source, line)
    SetActiveView(view)                    # brings its layout to the front
    SetActiveSource(line)                  # so its settings are on screen


main()
