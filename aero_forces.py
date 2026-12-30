# ParaView macro: downforce, drag, moment and aero balance
#
# How to use
#   1. In the Pipeline Browser, click your Extract Block (car surfaces only,
#      no ground, tunnel or volume) and make sure it has been applied.
#   2. Run this macro. The results are written in the corner of the 3D view.
#   3. Click "Aero forces" in the Pipeline Browser. In the Properties panel set
#      these, then click Apply:
#        Wheelbase    needed for the aero balance, in the units of the mesh
#        Front Axle   X, Y, Z of the point on the ground, on the car's
#                     centerline, below the front axle. Moments are taken about it.
#      Their starting values are set below.
#   The numbers are also in the second output, "Table". Open that in a SpreadSheet
#   View to read or export them. Everything updates when the Extract Block changes.
#   Before loading a saved state file that uses this, run the macro once so that
#   ParaView knows the filter.
#
# Axes: +X rearward, +Z up, +Y to the driver's right. Mesh in meters, forces in N.
#
# Method
#   force per area = -pressure * normal + wall_shear_stress   (outward normals)
#   moment         = sum of (position - front axle) x force
#   rear downforce = pitch moment / wheelbase
#   front downforce = total downforce - rear downforce
#   aero balance   = front downforce / total downforce
#   center of pressure = where the line of action of the total force crosses the
#                    ground, measured rearward from the front axle.
#                    Aero balance is also 1 - center of pressure / wheelbase.
#   Drag acts above the ground, so it moves some load from the front to the rear.
#   That is included. Front and rear are the loads at the tire contact patches.

import os
import tempfile

import paraview.simple
from paraview.simple import *

# ------------------------------------------------------------- settings -------
PRESSURE = 'pressure'              # scalar, gauge pressure
SHEAR    = 'wall_shear_stress'     # vector

WHEELBASE  = 1.53                  # front to rear axle; 0 = not set
FRONT_AXLE = [0.0, 0.0, 0.0]       # on the ground, below the front axle

NORMALS_POINT_OUT = True           # False if the mesh normals point into the car
# ------------------------------------------------------------------------------

# The filter behind the numbers. The macro hands it to ParaView as a plugin,
# which is what puts its settings in the Properties panel.
FILTER_PLUGIN = r'''
import numpy as np
from paraview.util.vtkAlgorithm import (VTKPythonAlgorithmBase, smdomain, smhint,
                                        smproperty, smproxy)
from vtkmodules.vtkCommonCore import vtkStringArray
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


def on_corners(poly, name, tri):
    """Value at each triangle's three corners, from point data or cell data."""
    a = poly.GetPointData().GetArray(name)
    if a is not None:
        return vtk_to_numpy(a).astype(float)[tri]
    a = poly.GetCellData().GetArray(name)
    return None if a is None else np.stack([vtk_to_numpy(a).astype(float)] * 3, axis=1)


def integrate(data, pressure, shear, origin, normal_sign):
    """Total force, and moment about origin, over every surface in data."""
    force, moment = np.zeros(3), np.zeros(3)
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
        xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)[tri] - origin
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
        print('Aero forces WARNING: skipped %d block(s) without both arrays.' % missing)
    if volume:
        print('Aero forces WARNING: skipped %d volume block(s).' % volume)
    return force, moment


@smproxy.filter(name='AeroForces', label='Aero Forces')
@smproperty.xml('<OutputPort name="Text" index="0"/><OutputPort name="Table" index="1"/>')
@smhint.xml('<OutputPort index="0" name="Text" type="text"/>')
@smproperty.input(name='Input', port_index=0)
@smdomain.datatype(dataTypes=['vtkDataSet', 'vtkCompositeDataSet'],
                   composite_data_supported=True)
class AeroForces(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=2, outputType='vtkTable')
        self.wheelbase, self.origin, self.normal_sign = 0.0, (0.0, 0.0, 0.0), 1
        self.pressure, self.shear = 'pressure', 'wall_shear_stress'

    def FillInputPortInformation(self, port, info):
        info.Set(self.INPUT_REQUIRED_DATA_TYPE(), 'vtkDataObject')
        return 1

    def _set(self, name, value):
        if getattr(self, name) != value:
            setattr(self, name, value)
            self.Modified()

    # Shown in the Properties panel
    @smproperty.doublevector(name='Wheelbase', default_values=0.0)
    def SetWheelbase(self, value):
        self._set('wheelbase', value)

    @smproperty.doublevector(name='FrontAxle', label='Front Axle',
                             default_values=[0.0, 0.0, 0.0])
    def SetFrontAxle(self, x, y, z):
        self._set('origin', (x, y, z))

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
        force, moment = integrate(vtkDataObject.GetData(inputs[0], 0), self.pressure,
                                  self.shear, self.origin, self.normal_sign)
        downforce = -force[2]
        rows = [('Downforce [N]', downforce, ''),
                ('Drag [N]', force[0], ''),
                ('Pitch moment, My [N m]', moment[1], '  (+ nose up)'),
                ('Roll moment, Mx [N m]', moment[0], ''),
                ('Yaw moment, Mz [N m]', moment[2], '')]
        note = ''
        if downforce > 0:
            rows.append(('Center of pressure [m]', moment[1] / downforce,
                         '  behind front axle'))
        if self.wheelbase > 0:
            rear = moment[1] / self.wheelbase
            front = downforce - rear
            rows += [('Front downforce [N]', front, ''), ('Rear downforce [N]', rear, '')]
            if downforce > 0:
                rows.append(('Aero balance [% front]', 100 * front / downforce, ''))
            else:
                note = '\nAero balance: not defined, there is no net downforce'
        else:
            note = '\nAero balance: set Wheelbase in the Properties panel, then Apply'

        text = '\n'.join('%s: %.*f%s' % (name, 3 if '[m]' in name else 1, value, unit)
                         for name, value, unit in rows) + note
        print('Aero forces\n  ' + text.replace('\n', '\n  '))
        shown = vtkStringArray()
        shown.SetName('Text')
        shown.InsertNextValue(text)
        vtkTable.GetData(outputs, 0).AddColumn(shown)

        names = vtkStringArray()
        names.SetName('Quantity')
        for row in rows:
            names.InsertNextValue(row[0])
        values = numpy_to_vtk(np.array([row[1] for row in rows]), deep=1)
        values.SetName('Value')
        table = vtkTable.GetData(outputs, 1)
        table.AddColumn(names)
        table.AddColumn(values)
        return 1
'''


def load_filter():
    if not hasattr(paraview.simple, 'AeroForces'):
        path = os.path.join(tempfile.mkdtemp(prefix='paraview_'), 'aero_forces_filter.py')
        with open(path, 'w') as f:
            f.write(FILTER_PLUGIN)
        LoadPlugin(path, remote=False, ns=vars(paraview.simple))


def main():
    load_filter()
    source = GetActiveSource()
    if source is None:
        raise RuntimeError('Click your Extract Block in the Pipeline Browser first.')
    result = paraview.simple.AeroForces(registrationName='Aero forces', Input=source)
    result.Wheelbase = WHEELBASE
    result.FrontAxle = FRONT_AXLE
    result.NormalSign = 1 if NORMALS_POINT_OUT else -1
    result.PressureName = PRESSURE
    result.ShearName = SHEAR
    result.UpdatePipeline()
    if result.GetDataInformation().GetNumberOfRows() == 0:
        Delete(result)
        raise RuntimeError('No forces were computed. See the message above.')

    view = GetActiveViewOrCreate('RenderView')
    text = Show(OutputPort(result, 0), view)
    text.WindowLocation = 'Upper Left Corner'
    text.Justification = 'Left'
    text.FontSize = 16
    SetActiveSource(result)                # so its settings are on screen
    Render(view)


main()
