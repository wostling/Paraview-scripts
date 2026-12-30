# ParaView macro: interactive lift and drag distributions along X and Y
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. It opens a new layout with two charts:
#        top:    lift and drag per metre of car length, along X
#        bottom: lift and drag per metre of span, along Y
#   3. To change a chart, click "Lift and drag along X" (or Y) in the Pipeline
#      Browser. In the Properties panel set Bins (how many), Plot Style (Line
#      or Bins) and an optional Custom Range, then click Apply.
#   Totals and warnings are printed to View > Output Messages (or the Python
#   Shell). The charts also update when you change the Extract Block.
#   Before loading a saved state file that uses these charts, run this macro
#   once so that ParaView knows the filter. An error about selecting the
#   Extract Block is fine at that point.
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

BINS_X = 150                       # starting number of bins along X
BINS_Y = 150                       # starting number of bins along Y
STYLE  = 'Line'                    # starting style: 'Line' or 'Bins'

FLOW_X = 1                         # +1: air flows toward +X (nose points to -X)
                                   # -1: air flows toward -X (nose points to +X)
NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

# The filter behind the charts. The macro hands it to ParaView as a plugin,
# which is what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkTable
from vtkmodules.vtkFiltersCore import vtkTriangleFilter
from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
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


def distribute(data, table, axis, bins, limits, steps, pressure, shear_name,
               flow_x, normal_sign, report):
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

    if steps:                                # histogram outline, from zero to zero
        position = np.repeat(lo + np.arange(bins + 1) * width, 2)
        curve = lambda f: np.concatenate(([0.0], np.repeat(per_length(f), 2), [0.0]))
    else:                                    # one point at the middle of each bin
        position = lo + (np.arange(bins) + 0.5) * width
        curve = per_length
    for name, values in (('XY'[axis], position), ('Lift per m', curve(lift)),
                         ('Drag per m', curve(drag))):
        column = numpy_to_vtk(values, deep=1)
        column.SetName(name)
        table.AddColumn(column)

    if report:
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


@smproxy.filter(name='LiftDragDistribution', label='Lift Drag Distribution')
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class LiftDragDistribution(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=1, outputType='vtkTable')
        self.bins, self.steps = 150, 0
        self.custom, self.limits = 0, (-1.0, 1.0)
        self.axis, self.flow_x, self.normal_sign = 0, 1, 1
        self.pressure, self.shear = 'pressure', 'wall_shear_stress'

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    # Shown in the Properties panel
    @smproperty.intvector(name='Bins', default_values=150)
    @smdomain.intrange(min=5, max=500)
    def SetBins(self, value):
        self._set('bins', max(1, value))

    @smproperty.xml("""
        <IntVectorProperty name="PlotStyle" label="Plot Style" command="SetPlotStyle"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Line"/>
            <Entry value="1" text="Bins"/>
          </EnumerationDomain>
        </IntVectorProperty>""")
    def SetPlotStyle(self, value):
        self._set('steps', value)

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
    @smproperty.intvector(name='Axis', default_values=0, panel_visibility='never')
    def SetAxis(self, value):
        self._set('axis', value)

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
        distribute(vtkDataObject.GetData(inputs[0], 0), vtkTable.GetData(outputs, 0),
                   self.axis, self.bins, limits, self.steps, self.pressure, self.shear,
                   self.flow_x, self.normal_sign, report=(self.axis == 0))
        return 1
'''


def load_filter():
    if not hasattr(paraview.simple, 'LiftDragDistribution'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'lift_drag_filter.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def distribution(source, axis, bins):
    result = paraview.simple.LiftDragDistribution(
        registrationName='Lift and drag along ' + 'XY'[axis], Input=source)
    result.Axis = axis
    result.Bins = bins
    result.PlotStyle = STYLE
    result.FlowX = FLOW_X
    result.NormalSign = 1 if NORMALS_POINT_OUT else -1
    result.PressureName = PRESSURE
    result.ShearName = SHEAR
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
    load_filter()
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    along_x = distribution(source, 0, BINS_X)
    along_y = distribution(source, 1, BINS_Y)

    layout = CreateLayout(name='Lift and drag distributions')
    top = layout.SplitVertical(0, 0.5)
    front, right = ('left', 'right') if FLOW_X > 0 else ('right', 'left')
    chart(along_x, 0, 'X [m], front of car on the ' + front, layout, top)
    chart(along_y, 1, 'Y [m], right side of car on the ' + right, layout, top + 1)
    SetActiveSource(source)
    RenderAllViews()
    return along_x, along_y, layout


main()
