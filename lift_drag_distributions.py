# ParaView macro: lift and drag distributions along X and Y
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. It opens a new layout with two line charts:
#        top:    lift and drag per metre of car length, along X
#        bottom: lift and drag per metre of span, along Y
#   Totals and warnings are printed to View > Output Messages (or the Python
#   Shell). The charts stay live: change the Extract Block and they update.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   Each surface triangle's force is split between the bins it crosses, in
#   proportion to the area inside each bin. No force is lost or counted twice,
#   and bins may be narrower than the mesh cells.

from paraview.simple import *

# ---------------------------------------------------------------- settings ---
PRESSURE = 'pressure'              # scalar, gauge pressure
SHEAR    = 'wall_shear_stress'     # vector

BINS_X = 150                       # number of points along X
BINS_Y = 150                       # number of points along Y
RANGE_X = None                     # None = fit the parts, or e.g. (-2.2, 0.8)
RANGE_Y = None                     # fix these to compare different designs

FLOW_X = -1                        # air flows toward -X (nose points to +X)
NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

FILTER_SCRIPT = r'''
import numpy as np
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk

AXIS, BINS, RANGE = @AXIS@, @BINS@, @RANGE@
PRESSURE, SHEAR = @PRESSURE@, @SHEAR@
FLOW_X, NORMAL_SIGN = @FLOW_X@, @NORMAL_SIGN@
REPORT = @REPORT@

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

corners, forces, shears, areas, pressures = [], [], [], [], []
missing = volume = 0
for block in leaves(self.GetInputDataObject(0, 0)):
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
    p = on_triangles(poly, PRESSURE, tri)
    tau = on_triangles(poly, SHEAR, tri)
    if p is None or tau is None:
        missing += 1
        continue
    xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)[tri]
    area_vec = 0.5 * np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area = np.linalg.norm(area_vec, axis=1)
    corners.append(xyz)
    areas.append(NORMAL_SIGN * area_vec)
    pressures.append(p)
    shears.append(tau * area[:, None])
    forces.append(-NORMAL_SIGN * p[:, None] * area_vec + tau * area[:, None])

if not corners:
    raise RuntimeError('No surface cells with "%s" and "%s" found. Select the Extract '
                       'Block that holds the car surfaces.' % (PRESSURE, SHEAR))
xyz, force = np.concatenate(corners), np.concatenate(forces)
shear, area_vec = np.concatenate(shears), np.concatenate(areas)
drag, lift = FLOW_X * force[:, 0], force[:, 2]

# Split every triangle between the bins it crosses. below() is the fraction of
# a triangle's area on the low side of a plane; a, b, c are its sorted corners.
s = np.sort(xyz[:, :, AXIS], axis=1)
lo, hi = RANGE if RANGE else (s[:, 0].min(), s[:, 2].max())
width = (hi - lo) / BINS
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
if not RANGE:
    index = np.clip(index, 0, BINS - 1)  # faces lying exactly on the end planes
inside = (index >= 0) & (index < BINS)

def per_length(f):
    return np.bincount(index[inside], (f[owner] * share)[inside], BINS) / width

table = self.GetOutputDataObject(0)
for name, values in (('XY'[AXIS], lo + (np.arange(BINS) + 0.5) * width),
                     ('Lift per m', per_length(lift)),
                     ('Drag per m', per_length(drag))):
    column = numpy_to_vtk(values, deep=1)
    column.SetName(name)
    table.AddColumn(column)

if REPORT:
    print('Lift and drag from %d surface triangles' % len(s))
    print('  Total lift: %.6g N (negative = downforce)' % lift.sum())
    print('  Total drag: %.6g N (shear part %.6g N)'
          % (drag.sum(), FLOW_X * shear[:, 0].sum()))
    if FLOW_X * shear[:, 0].sum() < 0:
        print('  WARNING: shear drag is negative. Check FLOW_X and the sign of ' + SHEAR + '.')
    if np.median(np.concatenate(pressures)) > 5e4:
        print('  WARNING: pressure looks absolute, not gauge. Subtract the reference pressure.')
    centre = xyz.mean(axis=(0, 1))
    if ((xyz.mean(axis=1) - centre) * area_vec).sum() < 0:
        print('  WARNING: normals seem to point into the car. Check NORMALS_POINT_OUT.')
    if missing:
        print('  WARNING: skipped %d block(s) without both arrays.' % missing)
    if volume:
        print('  WARNING: skipped %d volume block(s).' % volume)
'''


def distribution(source, axis, bins, limits):
    script = FILTER_SCRIPT
    for key, value in dict(AXIS=axis, BINS=bins, RANGE=limits, PRESSURE=PRESSURE,
                           SHEAR=SHEAR, FLOW_X=FLOW_X, REPORT=(axis == 0),
                           NORMAL_SIGN=1 if NORMALS_POINT_OUT else -1).items():
        script = script.replace('@%s@' % key, repr(value))
    result = ProgrammableFilter(registrationName='Lift and drag along ' + 'XY'[axis],
                                Input=source)
    result.OutputDataSetType = 'vtkTable'
    result.Script = script
    result.UpdatePipeline()
    if result.GetDataInformation().GetNumberOfRows() == 0:
        Delete(result)
        raise RuntimeError('No distribution was computed. See the message above.')
    return result


def chart(table, axis, axis_title, layout, cell):
    view = CreateView('XYChartView')
    if GetLayout(view) is not None:
        GetLayout(view).RemoveView(view)
    layout.AssignView(cell, view)
    view.ChartTitle = 'Lift and drag along ' + 'XY'[axis]
    view.BottomAxisTitle = axis_title
    view.LeftAxisTitle = 'Force per length [N/m]'
    display = Show(table, view, 'XYChartRepresentation')
    display.UseIndexForXAxis = 0
    display.XArrayName = 'XY'[axis]
    display.SeriesVisibility = ['Lift per m', 'Drag per m']
    display.SeriesLabel = ['Lift per m', 'Lift (negative = downforce)',
                           'Drag per m', 'Drag']
    display.SeriesColor = ['Lift per m', '0.145', '0.490', '0.878',
                           'Drag per m', '0.957', '0.447', '0.188']
    display.SeriesLineThickness = ['Lift per m', '2', 'Drag per m', '2']
    Render(view)


def main():
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    along_x = distribution(source, 0, BINS_X, RANGE_X)
    along_y = distribution(source, 1, BINS_Y, RANGE_Y)

    layout = CreateLayout(name='Lift and drag distributions')
    top = layout.SplitVertical(0, 0.5)
    front = 'front of car on the right' if FLOW_X < 0 else 'front of car on the left'
    chart(along_x, 0, 'X [m], ' + front, layout, top)
    chart(along_y, 1, 'Y [m]', layout, top + 1)
    SetActiveSource(source)
    RenderAllViews()
    return along_x, along_y, layout


main()
