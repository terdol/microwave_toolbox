# coding: utf-8
"""
References:
A compact 2-D full-wave finite-difference frequency-domain method for general guided wave structures.pdf
A Compact 2-D FDFD Method for Modeling Microstrip Structures With Nonuniform Grids and Perfectly Matched Layer.pdf
Lecture 12 -- Finite-Difference Analysis of Waveguides (CEM Lectures) (Used to reduce the matrix size)
"""
import os
from PySide6 import __file__ as filepath
dirname = os.path.dirname(filepath)
plugin_path = os.path.join(dirname, 'plugins', 'platforms')
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugin_path

import numpy as np
from numpy import matlib
import sys
# import scipy.linalg
import time
from numba import jit
# import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
try:
    from ..grid3 import CartesianGrid, getindiceordered
except ImportError:
    from grid3 import CartesianGrid, getindiceordered
# import scipy.sparse
from copy import deepcopy
from scipy.interpolate import griddata
# import scipy.constants as sabitler
import matplotlib.colorbar as mcolorbar
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as patches
from numpy.typing import NDArray, ArrayLike, DTypeLike
import inspect

nz = mcolors.Normalize()
co = 299_792_458
epso = 8.854187817e-12
mu_0 = 12.566370614e-7
np.set_printoptions(precision=4)


@jit
def gs_iteration(V, m1, m2, m3, m4, nx, ny, div, sorvalue, skipnodes):
    """
    Used to speed up Gauss-Seidel iteration using Numba. This function
    should be outside class definition due to Numba requirements.
    Speeds up the whole loop almost 80 times.
    """
    for i in range(1,nx):
        for j in range(1,ny):
            if (i,j) not in skipnodes:
                sum1=V[i-1,j] * m1[i-1,j-1] \
                    +V[i+1,j] * m2[i-1,j-1] \
                    +V[i,j+1] * m3[i-1,j-1] \
                    +V[i,j-1] * m4[i-1,j-1]
                V[i,j]=V[i,j]+(-V[i,j]+(sum1/div[i-1,j-1])) * sorvalue


class qs_2d:

    # finishedsim = QtCore.Signal(list)
    # finishedmesh = QtCore.Signal()

    def __init__(self, parent = None):
        # QtCore.QObject.__init__(self, parent)
        self.parts:list(tuple) = []
        self.dx = []
        self.dy = []
        self.xmin:float = 0
        self.ymin:float = 0
        self.posnodes:list[tuple[int,int]] = []
        self.negnodes:list[tuple[int,int]] = []
        self.gndnodes:list[tuple[int,int]] = []
        self.plot_field_cb = None #colorbar    

    def mesh(self, xres:float, yres:float):
        """Create rectangular mesh.

        Args:
            boxwidth (float): Width of metal box.
            boxheight (float): Height of metal box.
            xres (float): Resolution along x-axis.
            yres (float): Resolution along y-axis
            parts (list): List of parts

        Returns:
            tuple: A tuple containing the following elements:

                1. dx, 1-d array containing the length of grid cells along x
                2. dy, 1-d array containing the length of grid cells along y
                3. er, dielectric permittivity 2-d array
                4. erxx, average dielectric permittivity 2-d array along x
                5. eryy, average dielectric permittivity 2-d array along y
                6. erzz, average dielectric permittivity 2-d array along z
                7. metalnodesx, indices of x-oriented grid edges
                8. metalnodesy, indices of y-oriented grid edges
                9. metalnodesz, indices of z-oriented grid edges
                10. currentloops, indices of grid edges used to calculate current
                11. vlines, Field component and cell indices that are used to calculate voltage
        """
        boxwidth = self.boxwidth
        boxheight = self.boxheight
        parts = self.parts
        cg = CartesianGrid()
        kritikx = []
        kritiky = []

        kritikx.append(self.xmin)
        kritikx.append(self.xmin+boxwidth)
        kritiky.append(self.ymin)
        kritiky.append(self.ymin+boxheight)
        for part in parts:
            if part[0] == "dielectric":
                kritikx.append(part[2] - part[4]/ 2.0)
                kritikx.append(part[2] + part[4]/ 2.0)
                kritiky.append(part[3] - part[5]/ 2.0)
                kritiky.append(part[3] + part[5]/ 2.0)

            if part[0].startswith("metal"):
                kritikx.append(part[2] - part[4]/ 2.0)
                kritikx.append(part[2] + part[4]/ 2.0)
                kritiky.append(part[3] - part[5]/ 2.0)
                kritiky.append(part[3] + part[5]/ 2.0)

        cg.findsubregions(kritikx, kritiky, [0])
        print("kritikx ", kritikx)
        print("kritiky ", kritiky)
        cg.nu_grid(xres, yres, 1.0)
        # print(cg.dx)
        # print(cg.dy)
        # sys.exit(0)
        if (inspect.stack()[1][3] == "multilayer"):
            if cg.get_nof_sub(1) > len([part for part in parts if part[0] == "dielectric"]):
                for part in parts:
                    if part[0].startswith("metal"):
                        metal_y_subregion = cg.get_subregion_index_of_point(part[3], 1)
                        break
                print("metal_y_subregion = ", metal_y_subregion)
                d1 = cg.return_subregion_params(1, metal_y_subregion)[0]
                d2 = cg.return_subregion_params(1, metal_y_subregion + 1)[1]
                cg.customgrid(d1, d2, metal_y_subregion + 1, 1.2, 0, 1, 0)
                d1 = cg.return_subregion_params(1, metal_y_subregion)[0]
                d2 = cg.return_subregion_params(1, metal_y_subregion - 1)[1]
                cg.customgrid(d1, d2, metal_y_subregion - 1, 1.2, 1, 1, 0)
                cg.customgrid(0.5 * xres, yres, 1, 1.2, 2, 0, 0)
                cg.customgrid(0.5 * xres, yres, 0, 1.2, 1, 0, 0)
                cg.customgrid(0.5 * xres, yres, 2, 1.2, 0, 0, 0)

        dx = cg.dx
        dy = cg.dy
        dxcumsum = np.cumsum(cg.dx) + self.xmin
        dycumsum = np.cumsum(cg.dy) + self.ymin
        self.nx = nx = len(dx)
        self.ny = ny = len(dy)
        # Hucrelerdeki maddelerin epsilonları
        er = np.array(np.ones((nx, ny)))
        posnodes = []
        gndnodes = []
        negnodes = []
        print(f"{self.xmin=}")
        print(f"{self.ymin=}")
        print(f"{dx=}")
        print(f"{dy=}")
        print(f"{dxcumsum=}")
        print(f"{dycumsum=}")
        for part in parts:
            if part[0] == "dielectric":
                xi1 = getindiceordered(part[2] - (part[4]/ 2.0), dxcumsum)
                xi2 = getindiceordered(part[2] + (part[4]/ 2.0), dxcumsum)
                yi1 = getindiceordered(part[3] - (part[5]/ 2.0), dycumsum)
                yi2 = getindiceordered(part[3] + (part[5]/ 2.0), dycumsum)
                # print("diel ",xi1,xi2,yi1,yi2)
                for i in range(xi1-1, xi2):
                    for j in range(yi1-1, yi2):
                        er[i, j] = part[6]

            if part[0].startswith("metal"):
                cloop = []
                xi1 = getindiceordered(part[2] - (part[4]/ 2.0), dxcumsum)
                xi2 = getindiceordered(part[2] + (part[4]/ 2.0), dxcumsum)
                yi1 = getindiceordered(part[3] - (part[5]/ 2.0), dycumsum)
                yi2 = getindiceordered(part[3] + (part[5]/ 2.0), dycumsum)
                cc = getindiceordered((part[2]), dxcumsum)
                # if part[0] == "metalpos": print("xkucuk", xi1, part[2] - (part[4]/ 2.0))
                for i in range(xi1, xi2 + 1):
                    for j in range(yi1, yi2 + 1):
                        if j>0 and j<ny:
                            if i>0 and i<nx:
                                if part[0] == "metalpos":
                                    posnodes.append((i, j))
                                elif part[0] == "metalgnd":
                                    gndnodes.append((i, j))
                                elif part[0] == "metalneg":
                                    negnodes.append((i, j))

        # Effective permittivity valid for E-Fields
        erxx = np.array(np.ones((nx, ny + 1), float))
        eryy = np.array(np.ones((nx + 1, ny), float))
        erzz = np.array(np.ones((nx + 1, ny + 1), float))
        erxx[:nx, 0] = er[:nx, 0]
        erxx[:nx, ny] = er[:nx, ny - 1]
        erxx[:nx, 1:ny] = 0.5 * (er[:nx, :ny - 1] + er[:nx, 1:ny])

        eryy[0, :ny] = er[0, :ny]
        eryy[nx, :ny] = er[nx - 1, :ny]
        eryy[1:nx, :ny] = 0.5 * (er[:nx - 1, :ny] + er[1:nx, :ny])

        erzz[1:nx, 1:ny] = 0.25 * (er[1:nx, 1:ny] + er[1:nx, :ny - 1] + er[:nx - 1, 1:ny] + er[:nx - 1, :ny - 1])
        erzz[1:nx, 0] = 0.5 * (er[1:nx, 0] + er[:nx - 1, 0])
        erzz[1:nx, ny] = 0.5 * (er[1:nx, ny - 1] + er[:nx - 1, ny - 1])
        erzz[0, 1:ny] = 0.5 * (er[0, 1:ny] + er[0, :ny - 1])
        erzz[nx, 1:ny] = 0.5 * (er[nx - 1, 1:ny] + er[nx - 1, :ny - 1])

        erzz[0, 0] = er[0, 0]
        erzz[0, ny] = er[0, ny - 1]
        erzz[nx, ny] = er[nx - 1, ny - 1]
        erzz[nx, 0] = er[nx - 1, 0]
        self.dx = np.array(dx)
        self.dy = np.array(dy)
        self.er = er
        self.erxx = erxx
        self.eryy = eryy
        self.erzz = erzz
        self.posnodes = posnodes
        self.negnodes = negnodes
        self.gndnodes = gndnodes

    def quasistatic_solve(self, vacuum:bool=False, method:str="gs", max_iters:int=10000) -> NDArray:

        dx = self.dx
        dy = self.dy
        nx = len(dx)
        ny = len(dy)

        V = np.zeros((len(dx)+1, len(dy)+1), dtype=float)
        if vacuum:
            erxx = np.ones_like(self.erxx)
            eryy = np.ones_like(self.eryy)
        else:
            erxx = self.erxx
            eryy = self.eryy

        posnodes=list(set(self.posnodes))
        gndnodes=list(set(self.gndnodes))
        negnodes=list(set(self.negnodes))
        
        print(f"{posnodes=}")
        print(f"{gndnodes=}")
        # print(f"{negnodes=}")

        V_nx_y = V[:(nx-1),1:ny]
        V_px_y = V[2:(nx+1),1:ny]
        V_x_py = V[1:nx,2:(ny+1)]
        V_x_ny = V[1:nx,:(ny-1)]
        erxx_nx_y = erxx[:(nx-1),1:ny]
        erxx_px_y = erxx[2:(nx+1),1:ny]
        erxx_x_py = erxx[1:nx,2:(ny+1)]
        erxx_x_ny = erxx[1:nx,:(ny-1)]
        erxx_x_y = erxx[1:nx,1:ny]
        eryy_nx_y = eryy[:(nx-1),1:ny]
        eryy_x_y = eryy[1:nx,1:ny]
        eryy_px_y = eryy[2:(nx+1),1:ny]
        eryy_x_py = eryy[1:nx,2:(ny+1)]
        eryy_x_ny = eryy[1:nx,:(ny-1)]
        dxn = dx[:(nx-1),np.newaxis]
        # dyn = dy[:(ny-1),np.newaxis]
        dyn = dy[:(ny-1)]
        dxx = dx[1:nx,np.newaxis]
        # dyy = dy[1:ny,np.newaxis]
        dyy = dy[1:ny]
        ddx = (dx[1:nx]+dx[:(nx-1)])/2 
        ddy = (dy[1:ny]+dy[:(ny-1)])/2
        ddx = ddx[:,np.newaxis]
        # ddy = ddy[:,np.newaxis]
        ddy = ddy[:]
        sorvalue = 1.0
        begin = time.time()
        # if method=="gs":
        m1 = erxx_nx_y / dxn / ddx
        m2 = erxx_x_y / dxx / ddx
        m3 = eryy_x_y / dyy / ddy
        m4 = eryy_x_ny / dyn / ddy       
        div1 = ( erxx_x_y / dxx + erxx_nx_y / dxn ) / ddx \
            + ( eryy_x_y / dyy + eryy_x_ny / dyn ) / ddy
        
        for k,l in posnodes:
            V[k,l]=1
        for k,l in gndnodes:
            V[k,l]=0
        for k,l in negnodes:
            V[k,l]=-1
        energy=np.sum(V**2)

        for it in range(max_iters):
            # print(f"{it=}")
            if method=="gs":
                gs_iteration(V, m1, m2, m3, m4, nx, ny, div1, sorvalue, skipnodes=posnodes+gndnodes+negnodes)
                # for i in range(1,nx):
                #     for j in range(1,ny):
                #         sum1=V[i-1,j] * m1[i-1,j-1] \
                #         +V[i+1,j] * m2[i-1,j-1] \
                #         +V[i,j+1] * m3[i-1,j-1] \
                #         +V[i,j-1] * m4[i-1,j-1]
                #         V[i,j]=V[i,j]+(-V[i,j]+(sum1/div1[i-1,j-1])) * sorvalue

            elif method=="jacobi":
                # sum1 = V_nx_y * erxx_nx_y / dxn / ddx \
                #     + V_px_y * erxx_x_y / dxx / ddx   \
                #     + V_x_py * eryy_x_y / dyy / ddy   \
                #     + V_x_ny * eryy_x_ny / dyn / ddy       
                sum1 = V_nx_y * m1 \
                    + V_px_y * m2 \
                    + V_x_py * m3 \
                    + V_x_ny * m4       
                # div1 = (erxx_x_y/dxx + erxx_nx_y/dxn)/ddx \
                #     + (eryy_x_y/dyy + eryy_x_ny/dyn)/ddy
                V[1:nx,1:ny] = sum1 / div1

            newenergy=np.sum(V**2)
            # print(f"{energy=}")
            # print(f"{newenergy=}")
            if np.abs(newenergy-energy)/energy<0.0001:
                break
            energy = newenergy
        print(f"{it=}")
        end = time.time()
        delta_time = end - begin
        print(f"Elapsed time for voltage calculation: {delta_time}")
        print(f"Elapsed time per iteration for voltage calculation: {delta_time / (it+1)}")
        self.V = V
        return V

    def calc_energy(self, voltagedist: NDArray, vacuum:bool=False) -> float:
        utotal = 0
        if vacuum:
            erxx = np.ones_like(self.erxx)
            eryy = np.ones_like(self.eryy)
        else:
            erxx = self.erxx
            eryy = self.eryy
        V = voltagedist
        dx = self.dx
        dy = self.dy
        for i in range(len(dx)):
            for j in range(len(dy)):
                ex1 = (V[i,j]-V[i+1,j])/dx[i]
                ex2 = (V[i,j+1]-V[i+1,j+1])/dx[i]
                ey1 = (V[i,j]-V[i,j+1])/dy[j]
                ey2 = (V[i+1,j]-V[i+1,j+1])/dy[j]
                dx1 = epso * ex1 * erxx[i,j]
                dx2 = epso * ex2 * erxx[i,j+1]
                dy1 = epso * ey1 * eryy[i,j]
                dy2 = epso * ey2 * eryy[i+1,j]
                utotal += (ey2-ey1)*(dy2-dy1)*dx[i]/3 * dy[j]
                utotal += (dy1*(ey2-ey1)+ey1*(dy2-dy1))*dx[i]/2 * dy[j]
                utotal += (ey1*dy1*dx[i]) * dy[j]
                utotal += (ex2-ex1)*(dx2-dx1)*dy[j]/3*dx[i]
                utotal += (dx1*(ex2-ex1)+ex1*(dx2-dx1))*dy[j]/2*dx[i]
                utotal += (ex1*dx1*dy[j])*dx[i]
        utotal = utotal / 2
        return utotal

    def calc_capacitance(self) -> float:
        V = self.quasistatic_solve()
        self.V = V.copy()
        utotal = self.calc_energy(V)
        # Voltage=1 is assumed
        return 2 * utotal

    def calc_inductance(self) -> float:
        V = self.quasistatic_solve(vacuum=True)
        utotal = self.calc_energy(V, vacuum=True)
        # Voltage=1 is assumed
        C = 2 * utotal
        L = 1.0 / C / co**2
        return L
        
    def calc_Z_eps(self) -> tuple[float, float]:
        C = self.calc_capacitance()
        L = self.calc_inductance()
        Z = np.sqrt(L / C)
        eps = co ** 2 * L * C
        return Z, eps

    @classmethod
    def microstrip(cls, boxwidth, boxheight, dielheight, metalwidth, metalthickness, epsilon, freq, xres, yres):
        pass

    @classmethod
    def stripline(cls, boxwidth, boxheight, metalwidth, metalthickness, epsilon, freq, xres, yres):
        pass

    @classmethod
    def suspended(cls, boxwidth, boxheight, dielthickness, metalheight, metalwidth, metalthickness, epsilon, freq, xres, yres):
        pass

    @classmethod
    def multilayer(cls, boxwidth:float, boxheight:float, dielthickness:list[float], epsilon:list[float], metals:list[tuple], freq:float, xres:float, yres:float):
        """
        Multilayer substrate.

        Args:
            dielthickness (list): tabandan başlayarak yukarı dogru sirasiyla dielektriklerin kalinliklarinin listesi
            epsilon (list): tabandan başlayarak yukarı dogru sirasiyla dielektriklerin katsayilarinin listesi
            metals (list):şu elemanlardan oluşan dizi [terminaltype ("metalpos", "metalneg" or "metalgnd"), metalheight, metalwidth, metalthickness, metaloffset]
            metalheight (float): metalin alt yüzeyinin yüksekliği
        """
        obj = cls()
        obj.boxwidth = boxwidth
        obj.boxheight = boxheight
        obj.xmin = -boxwidth/2
        # obj.xmin = 0
        obj.ymin = -boxheight/2
        # resolution = boxwidth/50.0
        # print("yres= "+str(yres))
        # if yres == None:
            # yres = resolution
        # if xres == None:
            # xres = resolution
        # parts = []
        temp = 0
        for diel, eps in zip(dielthickness, epsilon):
            obj.parts.append(("dielectric", "rect", obj.xmin + boxwidth/ 2.0, obj.ymin + temp + diel/ 2.0, boxwidth, diel, eps))
            temp = temp + diel
        for metal in metals:
            terminaltype, metalheight, metalwidth, metalthickness, metaloffset = tuple(metal)
            obj.parts.append((terminaltype, "rect", obj.xmin + boxwidth/2.0 + metaloffset, obj.ymin + metalheight + metalthickness/2.0, metalwidth, metalthickness))
        obj.mesh(xres, yres)
        return obj
        # cc = getindice((boxwidth/ 2.0), dx, pmllayers[0])
        # print("cc= ", cc, getindice(metalheight, dy, pmllayers[2]))
        # vline = [(eyn(cc, i), dy[i]) for i in range(getindice(metalheight, dy, pmllayers[2]))]
        # return (dx, dy, er, erxx, eryy, erzz, metalnodesx, metalnodesy, metalnodesz, cloops, vlines, parts)


    def plot_parts(self, ekran, solid:bool=False, shift:tuple[float,float]=(0,0)):
        """
        Args:
            ekran: Matplotlib Axes object
            solid(bool): if True, use fill=true, else fill=false
        """
        parts = self.parts
        # ekran.add_patch(Rectangle((0.0, 0.0), p[4], p[5], fc='r'))
        for p in parts:
            if p[1] == "rect":
                if p[0] == "dielectric":
                    xo = p[2] - (p[4]/ 2.0)
                    yo = p[3] - (p[5]/ 2.0)
                    ekran.axes.add_patch(mpatches.Rectangle((xo+shift[0], yo+shift[1]), p[4], p[5], fill=solid, fc='green', alpha=0.2))
                elif p[0].startswith("metal"):
                    xo = p[2] - (p[4]/ 2.0)
                    yo = p[3] - (p[5]/ 2.0)
                    ekran.axes.add_patch(mpatches.Rectangle((xo+shift[0], yo+shift[1]), p[4], p[5], fill=solid, fc='red', alpha=0.2))

    def plot_grids(self, ekran):
        cx = np.cumsum(self.dx)
        cy = np.cumsum(self.dy)
        cx = np.insert(cx, 0, 0.0, axis=0)
        cy = np.insert(cy, 0, 0.0, axis=0)
        cx = (cx + self.xmin)# * scale
        cy = (cy + self.ymin)# * scale
        for xo in cx:
            ekran.axes.axvline(xo, 0, 1.0, linewidth=1, color="black")
        for yo in cy:
            ekran.axes.axhline(yo, 0, 1.0, linewidth=1, color="black")

    def plot_field(self, axes, scale:float=1.0, surface:bool=True, comp:str="Ex"):
        """
        For derivation of the formula for Ex and Ey [[id:20260219T080525.672178][E-field at a Voltage Node]].
        Args:
            surface(bool): if True, use contourf, else streamplot
            comp(str): "Ex","Ey"...
        """
        cx = np.cumsum(self.dx)
        cy = np.cumsum(self.dy)
        cx = np.insert(cx, 0, 0.0, axis=0)
        cy = np.insert(cy, 0, 0.0, axis=0)
        cx = cx + self.xmin
        cy = cy + self.ymin
        V = self.V
        nx = self.Nx
        ny = self.Ny
        X, Y = np.meshgrid(cx * scale, cy * scale)
        if comp=="V":
            Z = np.transpose(V)
        if comp.startswith("Ex") or comp.startswith("E_t"):
            Z = np.zeros_like(V)
            Z[0,1:ny] = (V[1,1:ny] - V[0,1:ny]) / self.dx[0]
            Z[-1,1:ny] = (V[-1,1:ny] - V[-2,1:ny]) / self.dx[-1]
            x3 = cx[2:nx+1] - cx[:nx-1]
            x2 = cx[1:nx] - cx[:nx-1]
            x3 = x3[:, np.newaxis]
            x2 = x2[:, np.newaxis]
            v31 = V[2:nx+1,1:ny] - V[:nx-1,1:ny]
            v21 = V[1:nx,1:ny] - V[:nx-1,1:ny]
            Z[1:nx,1:ny] = (v21 * x3 * (2 * x2 - x3) - v31 * x2**2) / (x2 * x3 * (x2 - x3))
            Ex = np.transpose(Z)
        if comp.startswith("Ey") or comp.startswith("E_t"):
            Z = np.zeros_like(V)
            Z[1:nx,0] = (V[1:nx,1] - V[1:nx,0]) / self.dy[0]
            Z[1:nx,-1] = (V[1:nx,-1] - V[1:nx,-2]) / self.dy[-1]
            x3 = cy[2:ny+1] - cy[:ny-1]
            x2 = cy[1:ny] - cy[:ny-1]
            x3 = x3[np.newaxis, :]
            x2 = x2[np.newaxis, :]
            v31 = V[1:nx,2:ny+1] - V[1:nx,:ny-1]
            v21 = V[1:nx,1:ny] - V[1:nx,:ny-1]
            Z[1:nx,1:ny] = (v21 * x3 * (2 * x2 - x3) - v31 * x2**2) / (x2 * x3 * (x2 - x3))
            Ey = np.transpose(Z)
        if "mag" in comp:
            if comp.startswith("E_t"):
                Z = np.sqrt(Ex**2 + Ey**2)
            elif comp.startswith("Ex"):
                Z=np.abs(Ex)
            elif comp.startswith("Ey"):
                Z=np.abs(Ey)
            pl = axes.contourf(X, Y, Z, vmin=Z.min() * 2, cmap=cm.rainbow, alpha=0.5)
            if self.plot_field_cb:
                self.plot_field_cb =  axes.get_figure().colorbar(pl, cax=self.plot_field_cb.ax)
            else:
                self.plot_field_cb = axes.get_figure().colorbar(pl)
        elif comp.startswith("E_t") and "vec" in comp:
            xi = np.linspace(self.xmin, self.xmin+self.boxwidth, 100)
            yi = np.linspace(self.ymin, self.ymin+self.boxheight, 100)
            print(np.shape(cx))
            print(np.shape(cy))
            print(np.shape(Ey))
            print(np.shape(Ey.flatten()))
            print(np.shape(np.tile(cx, len(cy))))
            Eyy = griddata((np.tile(cx, len(cy)), np.repeat(cy,len(cx))), Ey.flatten(), (xi[None, :], yi[:, None]), method='cubic')
            Exx = griddata((np.tile(cx, len(cy)), np.repeat(cy,len(cx))), Ex.flatten(), (xi[None, :], yi[:, None]), method='cubic')
            magE = np.sqrt(Exx**2 + Eyy**2)
            pl = axes.streamplot(xi, yi, np.real(Exx), np.real(Eyy), color=magE, density=2.0, cmap=cm.rainbow, linewidth=1, arrowstyle='->')
            if self.plot_field_cb:
                self.plot_field_cb =  axes.get_figure().colorbar(pl.lines, cax=self.plot_field_cb.ax)
            else:
                self.plot_field_cb = axes.get_figure().colorbar(pl)
        print(np.shape(X))
        print(np.shape(Y))
        print(np.shape(Z))

if __name__ == "__main__":
    #import time
    dd = np.ones(200)
    ddcs = np.cumsum(dd)
    cc=195.5
    print(ddcs)
    import time
    t1 = time.time()
    # for i in range(10000):
    print(getindice(cc,dd))
    t2 = time.time()
    # for i in range(10000):
    print(getindiceordered(cc,ddcs))
    t3 = time.time()
    print(t2-t1)
    print(t3-t2)
    sys.exit(0)
    #t1 = time.time()
    #for i in range(5000):
    #    getindice(4.9,dd)
    #t2 = time.time()
    #for i in range(5000):
    #    getindiceordered(4.9,ddcs)
    #t3 = time.time()
    #print(t2-t1)
    #print(t3-t2)
    #sys.exit(0)
    boxwidth = 3.1e-3  # WG genişliği
    boxheight = 1.55e-3 # WG yüksekliği
    dielheight = 1.55e-3
    metalwidth = 0.01
    metalthickness = 0.002
    freq = 77e9
    epsilon = 1.0
    # ms = microstrip(boxwidth, boxheight, dielheight, metalwidth, metalthickness, epsilon, freq)
    #ms = multilayer(boxwidth, boxheight, [dielheight], [epsilon], [[dielheight, metalwidth, metalthickness,0.0]], freq, pml_layers,0.001,0.002)
    #fig = plt.figure()
    out = fdfd_solve(*(list(ms[:-1]) + [freq]+[pml_layers]))
    #plot_field(fig.gca(), ms[0], ms[1], out[0][-1], ms[-1],pml_layers, surface=True,comp="Ey")
    # plot_field(fig.gca(), ms[0], ms[1], out[0][-1], ms[-1],pml_layers, surface=True,comp="H_t")
    #plot_grids(fig.gca(), ms[0], ms[1])
    #plot_parts(fig.gca(), ms[-1])
    print(out[0][0],out[0][1])
    ko=2*np.pi*freq/3e8
    kc=np.pi/boxwidth
    beta = np.sqrt(-kc**2+ko**2)
    print(beta/ko)
    print(2*np.pi/beta)
    #print(2*np.pi/(np.sqrt(np.real(out[0][0]))*ko))
    print(out[0][2])
    # print "eigs "
    # for i in out:
    #     print "i= ", i[0], i[1]
    # print ms[-2]

    # exn.Nx = eyn.Nx = hxn.Nx = hyn.Nx = Nx = 3
    # exn.Ny = eyn.Ny = hxn.Ny = hyn.Ny = Ny = 2
    # ind={}
    # for i in range(Nx+1):
        # for j in range(Ny+1):
            # print "exnnn ",i,j,exn.Nx,exn.Ny
            # if exn(i,j) is not None::
                # print "exn ",i,j,exn(i,j)
    # for i in range(Nx+1):
        # for j in range(Ny+1):
            # if eyn(i,j) is not None::
                # print "eyn ",i,j,eyn(i,j)
    # for i in range(Nx+1):
        # for j in range(Ny+1):
            # if hxn(i,j) is not None::
                # print "hxn ",i,j,hxn(i,j)
    # for i in range(Nx+1):
        # for j in range(Ny+1):
            # if hyn(i,j) is not None::
                # print "hyn ",i,j,hyn(i,j)

    # plt.show()
