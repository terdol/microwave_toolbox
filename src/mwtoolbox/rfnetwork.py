# -*-coding:utf-8-*-
# pragma pylint: disable=too-many-function-args
import sys

import numpy as np
from numpy.linalg import eig
from numpy.typing import NDArray, ArrayLike, DTypeLike
from typing import Any, Optional # , Self
from collections.abc import Callable

try:
    import scipy.interpolate
    import scipy.optimize
    import scipy.signal
except ImportError:
    print("Cannot import SciPy library")

##
# from scipy.linalg import eig
# from scipy.signal import get_window
import inspect
import itertools
import re

# from collections import defaultdict
from copy import deepcopy

try:
    import sympy as sp
except ImportError:
    print("Cannot import sympy library")

from numpy.lib.scimath import sqrt as csqrt

import mwtoolbox.network as network
import mwtoolbox.transmission_lines as tlines

from .genel import blackman_window, cmp, flatten, smooth, str_distance, change_format
from .myconstants import c0

fcoef = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9, "THZ": 1e12}


# type numtype = int | float | complex


def write_imp_dataset_files_for_hfss_numpy(
    freqs: NDArray[np.float64],
    imparray: NDArray[np.complex64],
    realimpfilename: str = "realimp",
    imagimpfilename: str = "imagimp",
) -> None:
    rimp = np.real(imparray)
    iimp = np.imag(imparray)
    resr = np.vstack((freqs, rimp))
    resi = np.vstack((freqs, iimp))
    np.savetxt(realimpfilename + ".tab", resr.T, delimiter="\t")
    np.savetxt(imagimpfilename + ".tab", resi.T, delimiter="\t")


def write_imp_dataset_files_for_hfss(
    freqs: NDArray[np.float64],
    imparray: NDArray[np.complex64],
    realimpfilename: str = "realimp",
    imagimpfilename: str = "imagimp",
) -> None:
    rimp = [a.real for a in imparray]
    iimp = [a.imag for a in imparray]

    with open(realimpfilename + ".tab", "w") as ff:
        for f, z in zip(freqs, rimp):
            print(str(f) + "\t" + str(z), file=ff)

    with open(imagimpfilename + ".tab", "w") as ff:
        for f, z in zip(freqs, iimp):
            print(str(f) + "\t" + str(z), file=ff)


def extract_rlgc(spr: "spfile", length: float) -> tuple[NDArray, NDArray]:
    """Extraction of RLGC parameters from S-parameters of a uniform transmission line.

    Args:
        spr (SPFILE): SPFILE object of two port network.
        length (float): Length of transmission line.

    Returns:
        tuple: tuple of two complex numpy arrays (Inductance per unit length, Characteristic impedance of the line).
    """
    freqs = np.asarray(spr.freqs)
    spr.s2abcd()
    spr.s2t()
    T11 = np.array(spr.tdata[:, 0])
    C = np.array(spr.abcddata[:, 2])
    B = np.array(spr.abcddata[:, 1])
    Zo = np.sqrt(B / C)
    gamma = -np.log(T11) / length
    Xs = Zo / gamma
    IndpL = np.imag(Xs) / (2 * np.pi * freqs * length)
    return IndpL, Zo


def write_impedance_as_s1p(filename: str, frequencies: ArrayLike, Z: ArrayLike) -> None:
    """
    Write impedance data in the form of s1p file with 50Ohm
    reference impedance.

    Args:
        filename(string): Output filename.
        frequencies(numpy.ndarray or list): Frequency array to which impedance data
            corresponds.
        Z(numpy.ndarray or list): Impedance array.
    """
    with open(filename, "w") as out:
        Zn = np.asarray(Z)
        freqs = np.asarray(frequencies)
        data = (Zn - 50.0) / (Zn + 50.0)
        print("# GHz S RI R 50", end="\n", file=out)
        # print("# GHz S RI",end="\n",file=out)
        for f, realpart, imagpart in zip(freqs / 1e9, np.real(data), np.imag(data)):
            print(
                "%2.12f    %-12.12f    %-12.12f" % (f, realpart, imagpart),
                end="\n",
                file=out,
            )


def write_impedance_as_table(filename: str, frequencies: NDArray, Z: NDArray) -> None:
    """
    Saves impedance array to a file in a specific format.

    Args:
        filename (str): The name of the file to be written.
        frequencies (NDArray): An array of frequency values.
        Z (NDArray): Complex impedance array.

    Returns:
        None
    """
    with open(filename, "w") as out:
        print("GHz\tReal(Z)\tImag(Z)", end="\n", file=out)
        for f, realpart, imagpart in zip(frequencies / 1e9, np.real(Z), np.imag(Z)):
            print(
                "%2.12f    %-12.12f    %-12.12f" % (f, realpart, imagpart),
                end="\n",
                file=out,
            )


def parse_format(line: str) -> tuple[str, str, str, Optional[int | float | complex]]:
    """
    Parse the option line of a Touchstone file.

    Args:
        line (string): Option line read from the file.

    Returns:
        4-tuple: data format, matrix type, frequency unit, ref. impedance
    """
    refimpedance: Optional[int | float | complex] = None
    line = line.strip().upper()
    a = line[1:].strip().split()
    for i in range(3):
        a[i] = a[i].upper()
        if a[i] in ["S", "Y", "Z", "G", "H"]:
            matrix_type = a[i]
        elif a[i] in ["DB", "MA", "RI"]:
            data_format = a[i]
        elif any(a[i] == x for x in ["HZ", "KHZ", "MHZ", "GHZ"]):
            frequency_unit = a[i]
    # data_format = a[2]
    # frequency_unit = a[0]
    # matrix_type = a[1]
    if len(a) == 3:
        refimpedance = None
    elif len(a) == 5:
        if a[-1] == "0":
            refimpedance = None
        else:
            refimpedance = float(a[4])
    elif len(a) == 6:
        # if all ports are renormalized to the same impedance and "Do not override port renormalizaiton"
        # is selected, then this complex impedance value is written to the option line as real-imaginary pair.
        refimpedance = float(a[4]) + float(a[5]) * 1j
    return data_format, matrix_type, frequency_unit, refimpedance


def generate_multiport_spfile(conf_filename: str, output_filename: str) -> None:
    """
    Configuration file format:
    - comments start by "#"
    - every line's format is: "i,j ? filename ? is, js". The meaning is "S(is,js) of touchstone file filename is S(i,j) of output_filename"

    Args:
        conf_filename(str): Name of the configuration filename.
        output_filename(str): Name of the output filename.

    """
    conffile = open(conf_filename)
    target_indices = []
    source_indices = []
    spfilelist = []
    spfiles = {}
    for line in conffile:
        line = line.strip()
        if len(line) > 0:
            if line[0] != "#":
                a = line.split("?")
                target_indices.append(tuple([int(k) for k in a[0].strip().split(",")]))
                source_indices.append(tuple([int(k) for k in a[2].strip().split(",")]))
                filename = a[1].strip()
                if filename not in spfiles:
                    spfiles[filename] = spfile(filename)
                spfilelist.append(filename)

    conffile.close()
    temp = []
    # for i in [list(k) for k in target_indices]:
    #     temp = temp + i
    for k in target_indices:
        temp += list(k)
    n_ports = max(temp)
    # fill missing target_indices using reciprocity
    for i in range(1, n_ports + 1):
        for j in range(1, n_ports + 1):
            if ((i, j) not in target_indices) and ((j, i) in target_indices):
                ind = target_indices.index((j, i))
                target_indices.append((i, j))
                source_indices.append(source_indices[ind])
                spfilelist.append(spfilelist[ind])

    newspfile = spfile(freqs=spfiles[spfilelist[0]].freqs, n_ports=n_ports)
    for i in range(len(target_indices)):
        newspfile.copy_data_from_spfile(
            target_indices[i][0],
            target_indices[i][1],
            source_indices[i][0],
            source_indices[i][1],
            spfiles[spfilelist[i]],
        )
    newspfile.write2file(output_filename)


def extract_gamma_ereff(
    filename_long_line: str, filename_short_line: str, dL: float, sm: int = 1
) -> tuple[NDArray, NDArray]:
    """Extraction of complex propagation constant (gamma) and complex effective permittivity from the S-parameters of 2 uniform transmission lines with different lengths.

    Args:
        filename_long_line (str): S-parameter filename of longer line.
        filename_short_line (str): S-parameter filename of shorter line. If None is given, only long line is used for extraction.
        dL (float): Difference of lengths of two lines (positive in meter). If filename_short_line is None, then this is the length of long line.
        sm (int, optional): If this is larger than 1, this is used as number of points for smoothing. Defaults to 1.

    Returns:
        tuple: tuple of two complex numpy arrays (gamma, er_eff).
    """
    if filename_short_line:
        sp1 = spfile(filename_short_line)
        sp2 = spfile(filename_long_line)
        if sm > 1:
            sp1.smoothing(sm)
            sp2.smoothing(sm)

        freks = sp1.freqs
        w = 2 * np.pi * freks

        net1 = sp2 - sp1
        net2 = -sp1 + sp2
        net1.s2abcd()
        net2.s2abcd()

        a1 = np.arccosh(0.5 * (net1.abcddata[:, 0] + net1.abcddata[:, 3]))  # Gamma.L
        a2 = np.arccosh(0.5 * (net2.abcddata[:, 0] + net2.abcddata[:, 3]))
        # a1=np.real(a1)+np.unwrap(np.imag(a1))*1j
        # a2=np.real(a2)+np.unwrap(np.imag(a2))*1j
        a1 = np.unwrap(a1)  # test this
        a2 = np.unwrap(a2)  # test this
        dA = 0.5 * (a1 + a2)
    else:
        sp2 = spfile(filename_long_line)
        if sm > 1:
            sp2.smoothing(sm)

        freks = sp2.freqs
        w = 2 * np.pi * freks

        sp2.s2abcd()
        a2 = np.arccosh(0.5 * (sp2.abcddata[:, 0] + sp2.abcddata[:, 3]))  # Gamma.L
        a2 = np.unwrap(a2)  # test this
        dA = a2

    gamma = dA / dL
    gamma = np.abs(np.real(gamma)) + 1j * np.abs(np.imag(gamma))
    er_eff = -((c0 * gamma / w) ** 2)
    return (gamma, er_eff)


def extract_gamma_ereff_all(
    files: list[str], Ls: list[float], sm: int = 1
) -> tuple[NDArray, NDArray]:
    """Extraction of average complex propagation constant (gamma) and complex effective permittivity from the S-parameters of multiple uniform transmission lines with different lengths.

    Args:
        files (list): List of S-parameter filenames of transmission lines.
        Ls (list): List of lengths of transmission lines in the same order as *files* parameter.
        sm (int, optional): If this is larger than 1, this is used as number of points for smoothing. Defaults to 1.

    Returns:
        tuple: tuple of two complex numpy arrays (gamma, er_eff).
    """
    files_Ls = list(zip(files, Ls))
    files_Ls.sort(key=lambda x: -x[1])
    pairs = list(itertools.combinations(files_Ls, 2))
    eeff_all: tuple[NDArray, ...] = ()
    gamma_all: tuple[NDArray, ...] = ()
    for pair in pairs:
        (gamma, eeff) = extract_gamma_ereff(
            pair[0][0], pair[1][0], pair[0][1] - pair[1][1], sm
        )
        eeff_all = eeff_all + (eeff,)
        gamma_all = gamma_all + (gamma,)
    gamma_av = np.sum(gamma_all) / len(pairs)
    eeff_av = np.sum(eeff_all) / len(pairs)
    return (gamma_av, eeff_av)


def cascade_2_ports(filenames: list[str]) -> "spfile":
    if isinstance(filenames[0], str):
        first = spfile(filenames[0])
    else:
        first = deepcopy(filenames[0])
    for i in range(1, len(filenames)):
        if isinstance(filenames[i], str):
            sp = spfile(filenames[i])
        else:
            sp = filenames[i]
        first.connect_network_1_conn(sp, 2, 1, False, inplace=1)
    return first


def average_networks(networks: "list[spfile|str]") -> "spfile":
    """
    Averages a list of network files.

    Args:
        networks (list[spfile|str]): A list of spfile objects or paths to network files to be averaged.

    Returns:
        spfile: An spfile object representing the average of the input networks.
    """
    spnetworks: "list[spfile]" = [
        spfile(x) if isinstance(x, str) else x for x in networks
    ]
    nop = spnetworks[0].get_no_of_ports()
    freks = spnetworks[0].freqs
    outputnetwork = spfile(freqs=freks, n_ports=nop)
    N = len(spnetworks)
    sdatas = [net.sdata for net in spnetworks]
    sdata = np.sum(sdatas) / N
    outputnetwork.sdata = sdata
    return outputnetwork


def untermination_method(
    g1: int | float | complex | NDArray,
    g2: int | float | complex | NDArray,
    g3: int | float | complex | NDArray,
    gL1: int | float | complex | NDArray,
    gL2: int | float | complex | NDArray,
    gL3: int | float | complex | NDArray,
    returnS2P: bool = False,
    freqs: None | ArrayLike = None,
) -> "spfile | tuple[NDArray, NDArray, NDArray]":
    """Determination of :math:`S_{11}`, :math:`S_{22}` and :math:`S_{21}=S_{12}` for a 2-port network network using 3 reflection coefficient values at port-1 for 3 terminations at port-2. :math:`S_{21}` can only be calculated with a sign ambiguity because it exists only as square in the formulae.

    Port-1: Input port.
    Port-2: Output port where load impedances are switched.

    Args:
        g1 (float, complex or ndarray): Reflection coefficient at port-1 when port-2 is terminated by a load with reflection coefficient gL1
        g2 (float, complex or ndarray): Reflection coefficient at port-1 when port-2 is terminated by a load with reflection coefficient gL2
        g3 (float, complex or ndarray): Reflection coefficient at port-1 when port-2 is terminated by a load with reflection coefficient gL3
        gL1 (float, complex or ndarray): Reflection coefficient of load at port-2 that gives g1 reflection coefficient at port-1
        gL2 (float, complex or ndarray): Reflection coefficient of load at port-2 that gives g2 reflection coefficient at port-1
        gL3 (float, complex or ndarray): Reflection coefficient of load at port-2 that gives g3 reflection coefficient at port-1
        returnS2P (boolean): If True, function returns an *spfile* object of the 2-port network, if False, it returns 3-tuple of S-parameter arrays. Default is False.
        freqs (numpy.ndarray, list): If returnS2P is True, this input is used as the frequency points of the returned *spfile* object. Default is None.

    Returns:
        tuple: Either 3-Element tuple of (S11, S22, S21) or *spfile* object, depending on returnS2P input.
    """
    N = len(g1)
    if isinstance(gL1, (float, complex)):
        gL1 = np.ones(N) * gL1
    if isinstance(gL2, (float, complex)):
        gL2 = np.ones(N) * gL2
    if isinstance(gL3, (float, complex)):
        gL3 = np.ones(N) * gL3
    S11 = np.zeros(N, dtype=complex)
    S22 = np.zeros(N, dtype=complex)
    S21 = np.zeros(N, dtype=complex)
    for i, (vg1, vg2, vg3, vgL1, vgL2, vgL3) in enumerate(
        zip(g1, g2, g3, gL1, gL2, gL3)
    ):
        B = np.array([[vg1], [vg2], [vg3]])
        A = np.array(
            [[vg1 * vgL1, -vgL1, 1], [vg2 * vgL2, -vgL2, 1], [vg3 * vgL3, -vgL3, 1]]
        )
        x = np.matmul(np.linalg.inv(A), B)
        S22[i] = x[0]
        S11[i] = x[2]
        S21[i] = np.sqrt((x[2] * x[0] - x[1]))
    if returnS2P:
        if freqs is None:
            freqs = np.linspace(1e9, 10e9, len(g1))
        ph = np.unwrap(np.angle(S21, deg=0))
        for i in range(1, len(ph)):
            phi1 = np.angle(S21[i - 1], deg=0)
            phi2 = np.angle(S21[i], deg=0)
            delta = np.abs(phi2 - phi1)
            if delta > 0.5 * np.pi and delta < 1.5 * np.pi:
                S21[i:] = -S21[i:]
        block = spfile(freqs=freqs, n_ports=2)
        block.sdata[:, 0] = S11
        block.sdata[:, 3] = S22
        block.sdata[:, 1] = S21
        block.sdata[:, 2] = S21
        return block
    else:
        return (S11, S22, S21)


def thru_line_gamma_extraction(
    thru: "str | spfile", line: "str | spfile", deltaL: float
) -> NDArray:
    """Extraction of transmission line propagation constant using S-parameters of THRU and LINE structures.
    Ref: Complex Permittivity Determination From Propagation Constant Measurements.

    Args:
        thru ([str, spfile]): 2-Port S-parameter filename or SPFILE object of THRU measurement
        line ([str, spfile]): 2-Port S-parameter filename or SPFILE object of LINE measurement

    Returns:
        numpy.ndarray: complex phase vector (:math:`-\gamma l`) of connecting line of LINE standard (in radian))
    """
    if isinstance(thru, spfile):
        Tthru = deepcopy(thru)
    else:
        Tthru = spfile(thru)
    if isinstance(line, spfile):
        Tline = deepcopy(line)
    else:
        Tline = spfile(line)
    freqs = Tthru.freqs
    n = len(freqs)
    Tthru.set_frequency_points(freqs)
    Tline.set_frequency_points(freqs)
    # Tline.s2t()
    # Tthru.s2t()
    T = Tline - Tthru
    T.s2t()
    eigvalues = np.zeros((n, 2), dtype=complex)
    for i in range(n):
        # M1 = Tline.tdata[i,:].reshape(2,2)
        # M2 = Tthru.tdata[i,:].reshape(2,2)
        # Sm = M1 @ np.linalg.inv(M2)
        Sm = T.tdata[i, :].reshape(2, 2)
        eigvalues[i, :] = np.linalg.eigvals(Sm)
    eig_av = 0.5 * (eigvalues[:, 1] + 1.0 / eigvalues[:, 0])
    gamma = np.log(eig_av) / deltaL
    return gamma


def thru_line_deembedding(
    thru_filename: "str|spfile",
    line_filename: "str|spfile",
    make_symmetric: bool = True,
) -> "tuple[spfile, NDArray]":
    """Extraction of transition S-parameters from THRU and LINE measurements. Transitions on both sides are assumed to be identical. For output *spfile* objects, port-1 is launcher side and port-2 is transmission line side. The length difference between LINE and THRU should be ideally :math:`\lambda/4`.
    The reference impedance for the 2. port of the transition should be the same as the characteristic impedance of the interconnecting line. So the reference impedances of the output *spfile* should be adjusted (without renormalizing S-parameters) after calling this function. The minimum frequency in the S-parameter files should be such that the phase difference between the measurements should be smaller than 2:math:`\pi`.

    Args:
        thru_filename ([str, spfile]): 2-Port S-parameter filename or SPFILE object of THRU measurement
        line_filename ([str, spfile]): 2-Port S-parameter filename or SPFILE object of LINE measurement

    Returns:
        tuple(spfile, numpy.ndarray): 2-Element tuple of (transition spfile, complex phase vector (:math:`-\gamma l`) of connecting line of LINE standard (in radian))
    """

    if isinstance(thru_filename, spfile):
        Tthru = thru_filename
    elif isinstance(thru_filename, str):
        Tthru = spfile(thru_filename)
    if isinstance(line_filename, spfile):
        Tline = line_filename
    elif isinstance(line_filename, str):
        Tline = spfile(line_filename)
    output = deepcopy(Tthru)
    freqs = Tthru.freqs
    Tthru.set_frequency_points(freqs)
    Tline.set_frequency_points(freqs)

    def findroots(a, b, c):
        # Used to find -1/S22
        r1 = (-b + np.sqrt(b * b - 4 * a * c)) / 2 / a
        r2 = (-b - np.sqrt(b * b - 4 * a * c)) / 2 / a
        roots = []
        for i in range(len(r1)):
            if np.abs(r1[i]) < np.abs(r2[i]):
                roots.append(r2[i])
            else:
                roots.append(r1[i])
        return np.array(roots)

    if make_symmetric:
        Tthru.make_symmetric()
        Tline.make_symmetric()

    A = Tthru.T(1, 1)
    B = Tthru.T(1, 2)
    D = Tthru.T(2, 2)

    A1 = Tline.T(1, 1)
    B1 = Tline.T(1, 2)
    D1 = Tline.T(2, 2)

    x1 = B * D1 - B1 * D
    x2 = 2 * B * x1 + D * (A * D1 - A1 * D)
    x3 = (B * B + A * D) * x1

    b = findroots(x1, x2, x3)
    a = (b + B) / D
    alpha = b * D / ((b + B) * D1 - B1 * D)
    gammaL = np.log(alpha)
    gammaLr = np.real(gammaL)
    gammaLi = np.imag(gammaL)
    gammaL = gammaLr + 1j * np.unwrap(gammaLi, discont=np.pi)
    t21 = np.sqrt(D / (b**2 - 1))
    t11 = t21 * a
    t22 = t21 * b
    t12 = (t11 * t22 - 1) / t21
    s11, s12, s21, s22 = tuple(network.t2s_list([t11, t12, t21, t22]))

    for i in range(len(freqs)):
        output.sdata[i, :] = [s11[i], s12[i], s21[i], s22[i]]

    return output, gammaL


def trl_launcher_extraction(
    thru_file: "str | spfile",
    line_file: "str | spfile",
    reflect_file: "str | spfile",
    refstd: bool | str = False,
) -> "tuple[spfile, spfile, NDArray]":
    """Extraction of launcher S-parameters by THRU, LINE, REFLECT calibration. For both output *spfile* objects, port-1 is launcher side and port-2 is transmission line side.
    Reference: TRL algorithm to de-embed a RF test fixture.pdf (Note that the T-Matrix definiton in the reference document is different than this library.)

    Args:
        thru_file (str): 2-Port S-parameter filename or *spfile* of THRU measurement
        line_file (str): 2-Port S-parameter filename or *spfile* of LINE measurement
        reflect_file (str): 2-Port S-parameter filename or *spfile* of REFLECT measurement
        refstd (boolean): True if OPEN is used as REFLECT standard and False (default) if SHORT is used

    Returns:
        tuple(spfile, spfile, numpy.ndarray): 3-Element tuple of (left side launcher spfile, right side launcher spfile, positive phase vector of connecting line of LINE standard (in radian) )
    """
    if isinstance(refstd, str):
        refstd = refstd.lower()
        if "s" in refstd:
            refstd = False
        elif "o" in refstd:
            refstd = True
        else:
            print("Wrong string argument for refstd parameter!")
    if isinstance(thru_file, spfile):
        Tthru = thru_file
    else:
        Tthru = spfile(thru_file)
    if isinstance(line_file, spfile):
        Tline = line_file
    else:
        Tline = spfile(line_file)
    if isinstance(reflect_file, spfile):
        Tref = reflect_file
    else:
        Tref = spfile(reflect_file)

    freqs = Tthru.freqs
    Tline.set_frequency_points(freqs)
    Tref.set_frequency_points(freqs)
    Tlauncherout = deepcopy(Tthru)
    Tlauncherin = deepcopy(Tthru)
    # Zthru = deepcopy(Tthru.refimpedance)
    # Zline = deepcopy(Tline.refimpedance)
    # Tthru1=Tthru.change_ref_impedance(50.0,0)
    # Tline1=Tline.change_ref_impedance(50.0,0)
    # Tm = (-Tthru1+Tline1)
    # Tn = (Tline1-Tthru1)
    Tm = -Tthru + Tline
    Tn = Tline - Tthru
    # Tm.change_ref_impedance(Zthru)
    # Tn.change_ref_impedance(Zline)
    Tm.s2t()
    Tn.s2t()

    def kokbul(a, b, c):
        r1 = (-b + np.sqrt(b * b - 4 * a * c)) / 2 / a
        r2 = (-b - np.sqrt(b * b - 4 * a * c)) / 2 / a
        if np.abs(r1) < 1.0 * np.abs(r2):
            return r1, r2
        else:
            return r2, r1

    s11 = Tthru.S(1, 1)
    s12 = Tthru.S(1, 2)
    s21 = Tthru.S(2, 1)
    s22 = Tthru.S(2, 2)

    s11s = Tref.S(1, 1)
    s22s = Tref.S(2, 2)

    faz = []
    for i in range(len(freqs)):
        # m11,m12,m21,m22 = tuple(Tm.tdata[i])
        m22, m21, m12, m11 = tuple(Tm.tdata[i])
        x1, x2 = kokbul(m21, m11 - m22, -m12)  # T12/T11=x1, T22/T21=x2
        # n11,n12,n21,n22 = tuple(Tn.tdata[i])
        n22, n21, n12, n11 = tuple(Tn.tdata[i])
        x3, x4 = kokbul(n21, n11 - n22, -n12)  # T12_/T11_=x3, T22_/T21_=x4
        x5 = (1 + x3 * s11[i]) / s21[i]  # T11/T11_=x5
        x6 = s12[i] / (s22[i] + x2)  # T21/T22_=x6

        A = x5 * (s22s[i] + x1) / (s22s[i] + x2)
        B = x6 * x4 * (1 + x4 * s11s[i]) / (1 + x3 * s11s[i])
        x7 = np.sqrt(A / B)  # T21_/T11_=x7

        gref = x7 * (1 + x4 * s11s[i]) / (1 + x3 * s11s[i])
        # print("gref=",gref,s11s[i])
        if refstd is False:
            if np.real(gref) > 0:
                x7 = -x7
        else:
            if np.real(gref) < 0:
                x7 = -x7
        # Assume T11_=1. Renormalization constant=1/sqrt(T22_-T12_ T21_)=1/sqrt(x4.x7-x3.x7)
        K1 = 1 / np.sqrt(x4 * x7 - x3 * x7)
        Tin_ = np.matrix([[1, x3], [x7, x4 * x7]])
        Tin_ = K1 * Tin_
        Tin = np.linalg.inv(Tin_)
        Tlauncherin.sdata[i, :] = network.t2s_list(
            [Tin[1, 1], Tin[1, 0], Tin[0, 1], Tin[0, 0]]
        )
        Tout = K1 * np.matrix([[x5, x1 * x5], [x6 * x4 * x7, x2 * x4 * x6 * x7]])
        Tlauncherout.sdata[i, :] = network.t2s_list(
            [Tout[1, 1], Tout[1, 0], Tout[0, 1], Tout[0, 0]]
        )
        faz.append(-np.log(m21 * x2 + m11))  # gamma.L
    # if np.abs(Tlauncherout.S(2,1,"phase"))[0]>90:
    # Tlauncherout.sdata[:,1]=-Tlauncherout.sdata[:,1]
    # Tlauncherout.sdata[:,2]=-Tlauncherout.sdata[:,2]
    # if np.abs(Tlauncherin.S(2,1,"phase"))[0]>90:
    # Tlauncherin.sdata[:,1]=-Tlauncherin.sdata[:,1]
    # Tlauncherin.sdata[:,2]=-Tlauncherin.sdata[:,2]
    Tlauncherout.snp2smp([2, 1], 1)
    return Tlauncherin, Tlauncherout, np.array(faz)


def merge_spfiles(spfilelist: "list[spfile]") -> "spfile":
    """This method merges multiple SPFILEs to a single one. The aim if to merge multiple SPFILEs defined for the same network at different frequency values. All SPFILEs are assumed to represent the same network except the frequencies. Port names are taken from the first SPFILE.

    Args:
        spfilelist(list): List of SPFILE objects.

    Returns:
        SPFILE object.
    """
    spout = deepcopy(spfilelist[0])
    n_ports = spfilelist[0].n_ports
    freqs = np.concatenate(tuple(a.freqs for a in spfilelist))

    refimpedance = [None] * n_ports
    for cc, sps in enumerate(spfilelist):
        n_freqs = len(sps.freqs)
        if not hasattr(sps.refimpedance, "__iter__"):
            for j in range(n_ports):
                if cc == 0:
                    refimpedance[j] = [sps.refimpedance] * n_freqs
                else:
                    refimpedance[j].extend([sps.refimpedance] * n_freqs)
        else:
            for i in range(n_ports):
                if not hasattr(sps.refimpedance[i], "__iter__"):
                    if cc == 0:
                        refimpedance[i] = [sps.refimpedance[i]] * n_freqs
                    else:
                        refimpedance[i].extend([sps.refimpedance[i]] * n_freqs)
                else:
                    if cc == 0:
                        refimpedance[i] = sps.refimpedance[i][:]
                    else:
                        refimpedance[i].extend(sps.refimpedance[i])

    gammas = [None] * n_ports
    for cc, sps in enumerate(spfilelist):
        n_freqs = len(sps.freqs)
        if not hasattr(sps.gammas, "__iter__"):
            for j in range(n_ports):
                if cc == 0:
                    gammas[j] = [sps.gammas] * n_freqs
                else:
                    gammas[j].extend([sps.gammas] * n_freqs)
        elif len(sps.gammas) > 0:
            for i in range(n_ports):
                if not hasattr(sps.gammas[i], "__iter__"):
                    if cc == 0:
                        gammas[i] = [sps.gammas[i]] * n_freqs
                    else:
                        gammas[i].extend([sps.gammas[i]] * n_freqs)
                else:
                    if cc == 0:
                        gammas[i] = list(sps.gammas[i][:])
                    else:
                        gammas[i].extend(sps.gammas[i])
    gammas = np.array(gammas)  ###
    roworder = freqs.argsort()
    spout.freqs = freqs[roworder]
    try:
        spout.refimpedance = [
            [refimpedance[p][k] for k in roworder] for p in range(n_ports)
        ]
    except Exception as e:
        print(f"Error at setting refimpedance: {repr(e)}")
        spout.refimpedance = None

    try:
        spout.gammas = gammas[np.ix_(list(range(n_ports)), roworder)]
    except Exception as e:
        print(f"Error at setting gammas: {repr(e)}")
        spout.gammas = None

    try:
        sdata = np.concatenate(tuple(a.sdata for a in spfilelist))
        spout.sdata = sdata[roworder, :]
    except Exception as e:
        print(f"Error at setting sdata: {repr(e)}")
        spout.sdata = None
    try:
        ydata = np.concatenate(tuple(a.ydata for a in spfilelist))
        spout.ydata = ydata[roworder, :]
    except Exception as e:
        print(f"Error at setting ydata: {repr(e)}")
        spout.ydata = None
    try:
        zdata = np.concatenate(tuple(a.zdata for a in spfilelist))
        spout.zdata = zdata[roworder, :]
    except Exception as e:
        print(f"Error at setting zdata: {repr(e)}")
        spout.zdata = None
    try:
        abcddata = np.concatenate(tuple(a.abcddata for a in spfilelist))
        spout.abcddata = abcddata[roworder, :]
    except Exception as e:
        print(f"Error at setting abcddata: {repr(e)}")
        spout.abcddata = None
    try:
        tdata = np.concatenate(tuple(a.tdata for a in spfilelist))
        spout.tdata = tdata[roworder, :]
    except Exception as e:
        print(f"Error at setting tdata: {repr(e)}")
        spout.tdata = None
    try:
        hdata = np.concatenate(tuple(a.hdata for a in spfilelist))
        spout.hdata = hdata[roworder, :]
    except Exception as e:
        print(f"Error at setting hdata: {repr(e)}")
        spout.hdata = None
    try:
        gdata = np.concatenate(tuple(a.gdata for a in spfilelist))
        spout.gdata = gdata[roworder, :]
    except Exception as e:
        print(f"Error at setting gdata: {repr(e)}")
        spout.gdata = None

    return spout


class spfile:
    """Class that represents an RF network. It can be used to read/write Touchstone files and process RF networks.

    Attributes:
        file_data_format(str): Format of the data in the file if the data is read from a Touchstone file. Possible values are "DB", "MA", "RI".
        file_freq_unit(str):
        file_name(str):
        refimpedance(list):
        sdata(numpy.ndarray):
        ydata(numpy.ndarray):
        zdata(numpy.ndarray):
        abcddata(list):
        tdata(list):
        port_names(list):
        gammas(numpy.ndarray): Gamma (propagation constant) values for each port. The shape of the array: (n_ports, frequencypoints). This data is typically read from a touchstone file exported from HFSS.
        inplace(int):
        sym_smatrix = None
        sym_params = dict()
        undefinedYindices=set()
        undefinedZindices=set()
        smatrix_type(int):  # 1: "power-wave"
                       # 2: "pseudo-wave"
                       # 3: "HFSS pseudo-wave"
        comments(list): # comments in the file before the format line
        sparam_gen_func = None # this function generates smatrix of the network given the frequency
        sparam_mod_func = None # this function modifies smatrix of the network given the frequency
        params(dict):
    """

    def __init__(
        self,
        filename: str = "",
        freqs: Optional[list | NDArray] = None,
        n_ports: int = 1,
        skiplines: int = 0,
        only_port_number: bool = False,
        force_number_of_ports: Optional[int] = None,
        smatrix_type: int = 1,
    ):
        self.file_data_format: str = "DB"
        self.file_freq_unit: str = "HZ"
        self.refimpedance: list = []
        self.sdata: Optional[NDArray] = None
        self.ydata: Optional[NDArray] = None
        self.zdata: Optional[NDArray] = None
        self.hdata: Optional[NDArray] = None
        self.gdata: Optional[NDArray] = None
        self.abcddata: Optional[NDArray] = None
        self.tdata: Optional[NDArray] = None
        self.port_names: list[str] = []
        self.gammas: Optional[NDArray] = np.array(
            []
        )  # np.array with shape (n_ports, frequencypoints)
        self.inplace: int = 1
        self.sym_smatrix = None
        self.sym_params: dict = dict()
        self.undefinedYindices: set = set()
        self.undefinedZindices: set = set()
        self.smatrix_type: int = smatrix_type
        self.header: list[str] = []  # comments in the file before the format line
        self.sparam_gen_func: Callable[[float], NDArray] = None
        self.sparam_mod_func: Callable[[float], NDArray] = None
        self.params: dict = {}
        self.file_name: str = filename
        if not filename == "":
            self.read_file(filename, skiplines, force_number_of_ports)
        else:
            self.refimpedance: list[float] = [50.0] * n_ports
            self.frequency_points: NDArray[float] = np.asarray(freqs)
            self.n_ports: int = n_ports
            ns = 0
            if freqs is not None:
                ns = len(self.frequency_points)
                self.normalized = 1  # normalized to 50 ohm if 1
            if ns > 0:
                self.sdata = np.zeros((ns, n_ports**2), complex)
                self.port_names = [""] * n_ports

    aliases = {
        "freqs": "frequency_points",
        "load_impedance": "z_load",
        "input_impedance": "z_in",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        name = self.aliases.get(name, name)
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        if name == "aliases":
            raise AttributeError  # http://nedbatchelder.com/blog/201010/surprising_getattr_recursion.html
        name = self.aliases.get(name, name)
        return object.__getattribute__(self, name)

    def copy(self):
        return deepcopy(self)

    def set_smatrix_type(self, smatrix_type: int): #  -> Self:
        self.smatrix_type = smatrix_type
        return self

    def change_smatrix_type(self, smatrix_type: int) -> None:
        """
        Change S-Matrix formulation and re-calculate S-parameters.

        Args:
            smatrix_type(int): S-Matrix type. Possible values:
                               1: Power-Wave, 2:Pseudo-Wave, 3: HFSS Pseudo-Wave
        """

        refimpedance = deepcopy(self.refimpedance)
        self.change_ref_impedance(50.0)
        self.smatrix_type = smatrix_type
        self.change_ref_impedance(refimpedance)

    def copy_data_from_spfile(
        self,
        local_i: int,
        local_j: int,
        source_i: int,
        source_j: int,
        sourcespfile: "spfile",
    ) -> None:
        """This method copies S-parameter data from another SPFILE object"""
        local_column = (local_i - 1) * self.n_ports + (local_j - 1)
        self.sdata[:, local_column] = sourcespfile.data_array(
            data_format="COMPLEX", i=source_i, j=source_j
        )
        self.zdata = None
        self.ydata = None
        self.abcddata = None
        self.tdata = None

    def set_frequencies_wo_recalc(self, freqs: list[float] | NDArray) -> None:
        """Directly sets the frequencies of this network, but does not re-calculate S-parameters.

        Args:
            freqs (list or ndarray): New frequency values
        """
        self.freqs = np.array(freqs)

    def set_port_name(self, name: str, i: int) -> None:
        """Set name of a specific port.

        Args:
            name(str): New name of the port
            i(int): Port number
        """
        self.port_names[i - 1] = name

    def port_numbers_from_names(self, *names: list) -> list:
        """
        This function returns the list of port numbers corresponding to the exact port names given as input parameters.

        Args:
            names(str): Port names are given as arguments in order.

        Returns:
            list of port numbers in order.
        """
        return [
            self.port_names.index(n) + 1 if isinstance(n, str) else n for n in names
        ]

    def port_numbers_from_names2(self, *names: list) -> tuple:
        """
        This function returns the list of port numbers corresponding to the port names given as input parameters. For each port name, the port number with closest name is returned. Levenshtein distance is used.

        Args:
            names(str): Port names are given as arguments in order.

        Returns:
            list of port numbers in order.
        """
        pnames = self.port_names
        n = len(pnames)
        pn = []
        for name in names:
            dists = sorted(
                [
                    (str_distance(name.lower(), pnames[i].lower())[0], i + 1)
                    for i in range(n)
                ],
                key=lambda x: x[0],
            )
            if dists[0][0] == dists[1][0]:
                print("Error finding port number matching the port name.")
            else:
                pn.append(dists[0][1])
        return tuple(pn)

    def port_numbers_from_names3(self, *names: list, cutoff: float = 0.3) -> tuple:
        """
        This function returns the list of port numbers corresponding to the port names given as input parameters. For each port name, the port number with closest name is returned. Difflib builtin library is used. By default, a cutoff value of 0.3 is used and -1 is returned when no match is found for an input port name.

        Args:
            names(str): Port names are given as arguments in order.
            cutoff(float, optional): Cutoff value used at difflib library. It should be between 0.0 and 1.0. 1.0 means is perfect match.

        Returns:
            list of port numbers in order.
        """
        import difflib

        pnames = [x.lower() for x in self.port_names]
        # pn = []
        # for name in names:
        #     closestmatch = difflib.get_close_matches(name.lower(), pnames, n=1, cutoff=0.3)
        #     if len(closestmatch) == 0:
        #         print(f"No match for {name}!")
        #         pn.append(-1)
        #     else:
        #         pn.append(pnames.index(closestmatch[0])+1)
        # return tuple(pn)
        return tuple(
            [
                pnames.index(closestmatch[0]) + 1
                if len(
                    closestmatch := difflib.get_close_matches(
                        name.lower(), pnames, n=1, cutoff=0.3
                    )
                )
                > 0
                else -1
                for name in names
            ]
        )

    def port_numbers_from_names4(self, *names: list) -> tuple:
        """
        This function returns the list of port numbers corresponding to the names given as input parameters. For each name input, the name is splitted with "*" character to create a list of string pieces. Then if all these pieces are included in a port_name of the network, the index of this port_name is assigned to the input portname.

        Args:
            names(str): Port names are given as arguments in order.

        Returns:
            list of port numbers in order.
        """
        inames = [x.lower() for x in names]
        pnames = [x.lower() for x in self.port_names]
        rnumbers = []
        pnumbers = list(range(1, self.n_ports + 1))
        for name in inames:
            aa = name.split("*")
            for i, pn in enumerate(zip(pnumbers, pnames)):
                if all([x in pn for x in aa]):
                    rnumbers.append(i)
                    pnames.pop(pn)
                    pnumbers.pop(i)
                    break
            # print(f"Port number could not be detected for port name: {name}!")
            raise RuntimeError(
                f"Port number could not be detected for port name: {name}!"
            )
        return tuple(rnumbers)

    def set_data_points(
        self, m: int, indices: tuple[int, ...], x: int | float | complex | list
    ) -> None:
        """
        Set the value for some part of S-parameter data.

            .. math:: S_{i j}[m:m+len(x)]=x

        Args:
            m (int): Starting frequency indice
            indices (tuple of int): Parameters to be set (i,j)
            x (number or list): New value. If this is a number, it is converted to a list.
        """
        if isinstance(x, (int, float, complex)):
            x = [x]
        (i, j) = indices
        # for k in range(len(x)):
        #     self.sdata[k+m,(i-1)*self.n_ports+(j-1)] = x[k]
        self.sdata[m : (m + len(x)), (i - 1) * self.n_ports + (j - 1)] = x[:]
        self.zdata = None
        self.ydata = None
        self.tdata = None
        self.abcddata = None

    def column_of_data(self, i: int, j: int) -> int:
        """
        Gets the indice of column at *sdata* matrix corresponding to :math:`S_{i j}`
        For internal use of the library.

        Args:
            i (int): First index
            j (int): Second index

        Returns:
            int: Index of column
        """
        return (i - 1) * self.n_ports + (j - 1)

    def set_sym_smatrix(self, SM: "sympy.Matrix") -> None:
        """
        This function is used to set arithmetic expression for S-Matrix, if S-Matrix is defined using symbolic variables.

        Args:
            SM (sympy.Matrix): Symbolic ``sympy.Matrix`` expression for S-parameter matrix
        """
        self.sym_smatrix = SM
        f = sp.Symbol("f")
        if f in self.sym_smatrix.free_symbols:
            self.sparam_gen_func = lambda x: self.sym_smatrix.subs((f, x)).evalf()
        else:
            self.sparam_gen_func = lambda x: self.sym_smatrix.evalf()
        self.set_frequency_points(self.freqs)

    def set_sym_params(self, paramdict: dict) -> None:
        """
        This function is used to set the values of symbolic variables of the network. This is used if the S-Matrix of the network is defined by an arithmetic expression containing symbolic variables. This property is used in conjunction with *sympy* library for symbolic manipulation. Arithmetic expression for S-Matrix is defined by ``set_sym_smatrix`` function.

        Args:
            paramdict (dict): This is a dictionary containing the values of symbolic variables of the network.
        """
        self.sym_params = paramdict
        if self.sym_smatrix:
            sym_smatrix = self.sym_smatrix
            if len(self.sym_params.keys()) > 0:
                sym_smatrix.subs(list(self.sym_params.items()))
            f = sp.Symbol("f")
            if f in self.sym_smatrix.free_symbols:
                self.sparam_gen_func = lambda x: self.sym_smatrix.subs((f, x)).evalf()
            else:
                self.sparam_gen_func = lambda x: self.sym_smatrix.evalf()
            self.set_frequency_points(self.freqs)

    def set_sparam_gen_func(self, func: Callable = None) -> None:
        """
        This function is used to set the function that generates S-parameters from frequency.

        Args:
            func (function, optional): function to be set. Defaults to None.
        """
        self.sparam_gen_func = func
        if func:
            for i, f in enumerate(self.freqs):
                self.set_smatrix_at_frequency_point(i, func(f))

    def set_sparam_mod_func(self, func=None) -> None:
        """
        This function is used to set the function that generates S-parameters from frequency.

        Args:
            func (function, optional): function to be set. Defaults to None.
        """
        self.sparam_mod_func = func

    def set_smatrix_at_frequency_point(
        self, indices: list[int], smatrix: NDArray
    ) -> None:
        """
        Set S-Matrix at frequency indices.

        Args:
            indices (list): List of frequency indices
            smatrix (numpy.matrix): New S-Matrix value which is to be set at all *indices*
        """
        c = np.shape(smatrix)[0]
        smatrix = smatrix.reshape(c * c)
        if isinstance(indices, int):
            indices = [indices]
        for i in indices:
            self.sdata[i, :] = np.asarray(smatrix)
        self.zdata = None
        self.ydata = None
        self.tdata = None
        self.abcddata = None

    def make_symmetric(self, kind: int = 1, inplace: int = -1) -> "spfile":
        """
        Make SPFILE symmetric by taking the average of S11 and S22. S12=S21 assumed.

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: Modified spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        sdata = obj.sdata  # to speed-up
        new_sdata = deepcopy(sdata)
        if kind == 1:
            new_sdata[:, 0] = 0.5 * (sdata[:, 0] + sdata[:, -1])
            new_sdata[:, -1] = 0.5 * (sdata[:, 0] + sdata[:, -1])
        elif kind == 2:
            new_sdata[:, 0] = sdata[:, 0]
            new_sdata[:, -1] = sdata[:, 0]
        obj.sdata = new_sdata
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def flip(self, inplace: int = 0) -> "Optional[spfile]":
        """
        Special case of :snp2smp: function for 2-port networks.

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to 0.

        Returns:
            spfile: Modified spfile object
        """
        if self.n_ports == 2:
            return self.snp2smp([2, 1], inplace=inplace)
        else:
            print("The number of ports should be 2 for flip operation!")
            return None

    def single2mixed_2ports(self, inplace: int = -1):
        """
        This method changes the port numbering of the network. Port j of new network corresponds to ports[j] in old network. if the length of "ports" argument is lower than number of ports, remaining ports are terminated with current reference impedances and number of ports are reduced.

            .. ditaa::

                   +-------+
                   |       |
               1---+       +-----3
                   |       |
               2---+       +-----4
                   |       |
                   +-------+


        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: Modified spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        sdata = obj.sdata
        ps = obj.n_ports
        M = network.single2mixed_M()
        for i in len(sdata):
            S = np.matrix(sdata[i, :]).reshape(ps, ps)
            S = M * S * M.I
            sdata[i, :] = S.reshape(ps**2)
        return obj

    def snp2smp(self, ports: list[int], inplace: int = -1) -> "spfile":
        """
        This method changes the port numbering of the network. Port j of new network corresponds to ports[j] in old network. if the length of "ports" argument is lower than number of ports, remaining ports are terminated with current reference impedances and number of ports are reduced.

        Args:
            ports (list): New port order
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: Modified spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        if list(range(1, self.n_ports + 1)) == ports:
            return obj
        portsi = [x - 1 for x in ports]
        ns = len(obj.freqs)
        ps = obj.n_ports
        newps = len(ports)
        sdata = obj.sdata
        new_sdata = np.zeros([ns, newps * newps]).astype(complex)
        for i in range(newps):
            for j in range(newps):
                n = (i) * newps + (j)
                m = (portsi[i]) * ps + (portsi[j])
                new_sdata[:, n] = sdata[:, m]
        obj.sdata = new_sdata
        obj.n_ports = newps
        try:
            obj.refimpedance = [obj.refimpedance[x] for x in portsi]
        except TypeError:
            pass
        try:
            # obj.gammas = [obj.gammas[x] for x in portsi]
            obj.gammas = obj.gammas[portsi]
        except Exception as e:
            print(f"{inspect.getframeinfo(inspect.currentframe()).lineno}: {repr(e)}")
        names = obj.port_names
        obj.port_names = [names[portsi[i]] for i in range(obj.n_ports)]
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def swap_ports(self, port_pairs: list[tuple[int, int]], inplace: int = -1):
        """
        Swap ports of the RF network. Easier alternative to snp2smp method.

        Args:

            port_pairs (list of tuples): A list of 2-tuples of integers showing the ports to be swapped. These port pairs are swapped in order.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.
        Return:

            SPFILE object.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        port_order = list(range(1, obj.n_ports + 1))
        for i, j in port_pairs:
            port_order[i - 1], port_order[j - 1] = j, i
        obj.snp2smp(port_order)
        return obj

    def remove_ports(self, ports: list[int], inplace: int = -1):
        """
        Remove given ports of the RF network from S-parameter
        representation. Removed ports are still terminated with
        current reference impedance. Easier alternative to snp2smp
        method.

        Args:

            ports (list of ints): A list of ports to be removed.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Return:

            SPFILE object.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        port_order = list(range(1, obj.n_ports + 1))
        for i in ports:
            port_order.remove(i)
        obj.snp2smp(port_order)
        return obj

    def remove_frequencies(self, freqs: list[float], tol: float = 1, inplace: int = -1):
        """
        Remove given frequencies.

        Args:

            freqs (list of floats): A list of frequencies to be removed.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Return:

            SPFILE object.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        boolarr = [False] * len(obj.freqs)
        for fr in freqs:
            boolarr1 = np.array(np.abs(obj.freqs - fr) < tol)
            boolarr = boolarr | boolarr1
        freqs = obj.freqs[~boolarr]
        obj.set_frequency_points(freqs)
        return obj

    def remove_duplicate_freqs(
        self,
        abstol: Optional[float] = None,
        reltol: Optional[float] = None,
        inplace: int = -1,
    ) -> "spfile":
        """This function removes duplicate frequency points. Latter frequency point is retained.

        Args:
            abstol(float, optional): If given, used as absolute minimum difference between the frequencies to be compared. Default is None.
            reltol(float, optional): If given, used as relative minimum difference between the frequencies to be compared. Default is None.

        Returns:
            SPFILE object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        points_to_be_deleted = []
        for i in range(len(obj.freqs) - 1):
            abscriteria = False
            if abstol:
                abscriteria = obj.freqs[i] > (obj.freqs[i + 1] - abstol)
            relcriteria = False
            if reltol:
                relcriteria = obj.freqs[i] > (obj.freqs[i + 1] * (1 - reltol))
            if abscriteria and relcriteria:
                points_to_be_deleted.append(i + 1)
        # print(f"{points_to_be_deleted=}")
        obj.freqs = np.delete(obj.freqs, points_to_be_deleted)
        # print(obj.refimpedance)
        try:
            obj.refimpedance = [
                [
                    obj.refimpedance[p][k]
                    for k in range(len(obj.refimpedance[p]))
                    if k not in points_to_be_deleted
                ]
                for p in range(obj.n_ports)
            ]
            np.delete(obj.gammas, points_to_be_deleted, 1)

        except Exception as e:
            print(f"{inspect.getframeinfo(inspect.currentframe()).lineno}: {repr(e)}")
        if obj.sdata is not None:
            obj.sdata = np.delete(obj.sdata, points_to_be_deleted, axis=0)
        if obj.ydata is not None:
            obj.ydata = np.delete(obj.ydata, points_to_be_deleted, axis=0)
        if obj.zdata is not None:
            obj.zdata = np.delete(obj.zdata, points_to_be_deleted, axis=0)
        if obj.abcddata is not None:
            obj.abcddata = np.delete(obj.abcddata, points_to_be_deleted, axis=0)
        if obj.tdata is not None:
            obj.tdata = np.delete(obj.tdata, points_to_be_deleted, axis=0)
        if obj.gdata is not None:
            obj.gdata = np.delete(obj.gdata, points_to_be_deleted, axis=0)
        if obj.hdata is not None:
            obj.hdata = np.delete(obj.hdata, points_to_be_deleted, axis=0)

        return obj

    def scaledata(
        self, scale: float = 1.0, dataindices: Optional[list[tuple[int, int]]] = None
    ) -> None:
        """
        Multiply all elements in S-parameter matrices by *scale*.
        """
        if not dataindices:
            for i in range(self.n_ports**2):
                self.sdata[:, i] = self.sdata[:, i] * scale
        else:
            for i, j in dataindices:
                m = self.column_of_data(i, j)
                self.sdata[:, m] = self.sdata[:, m] * scale
        self.zdata = None
        self.ydata = None
        self.tdata = None
        self.abcddata = None

    def read_file_again(self) -> None:
        """
        Network data is read from the file named *filename*.
        """
        self.read_file(self.file_name)

    @staticmethod
    def get_port_count_from_extension(ext: str) -> int:
        """
        Extract number of ports from the extension of Touchstone file.
        """
        m = re.search(r"[syzgh](\d+)p*", ext)
        if m:
            return int(m.group(1))
        else:
            print(f"Wrong file extension ({ext})!")
            sys.exit(1)

    def read_file(
        self,
        filename: str,
        skiplines: int = 0,
        force_number_of_ports: Optional[int] = None,
    ) -> int:
        """
        Network data is read from file. *filename* attribute of object is set with given argument.

        Args:
            filename(str): Name of the file to be read. Its extension should be either "ts" of in the form of "sNp" or "sN".
            skiplines(int, optional): This option is used if some beginning lines will be ignored. Default value is 0.
            only_port_number(bool, optional): If True, the aim of the file reading is only to get the number of ports and the process is terminated once the port number is determined. Default is False.
        """
        self.gdata = None
        self.hdata = None
        self.abcddata = None
        self.tdata = None
        self.ydata = None
        self.zdata = None
        self.sdata = None

        self.file_name = file_name = str(filename)
        ext = file_name.split(".")[-1].lower()
        version = 2 if ext == "ts" else 1
        ps = self.n_ports = (
            force_number_of_ports
            if force_number_of_ports
            else self.get_port_count_from_extension(ext)
        )

        try:
            with open(file_name, "r") as f:
                linesread = f.readlines()[skiplines:]
        except Exception as e:
            print("Error opening the file: " + file_name + "\n")
            sys.exit(1)

        self.header = [
            line
            for line in linesread
            if (
                line.startswith("! ")
                and not (
                    line.startswith("! Port Impedance") or line.startswith("! Gamma")
                )
            )
        ]
        lines = []
        self.port_names = [""] * ps

        # Matching pattern for port names (for files exported from HFSS)
        pat = r"\!\s+Port\[(\d+)\]\s+=\s+(.+):?(\d+)?"

        # Matching pattern for parameters (for files exported from HFSS)
        pat1 = r"\!\s+(\$?\w+)\s+=\s+(-?\d*\.?\w+)\s*"

        imps = []
        gammas = []
        index = 0
        while index < len(linesread):
            x = linesread[index].strip()
            matchObj = re.match(pat, x)
            matchObj1 = re.match(pat1, x)
            if matchObj:
                if len(matchObj.groups()) == 4:
                    # group(3) is the mode number for DrivenModal designs
                    self.port_names[int(matchObj.group(1)) - 1] = (
                        matchObj.group(2) + "_" + matchObj.group(3)
                    )
                else:
                    self.port_names[int(matchObj.group(1)) - 1] = matchObj.group(2)
            elif matchObj1:
                self.params[matchObj1.group(1)] = matchObj1.group(2)
            elif len(x) > 0:
                if x[0] == "#":
                    (
                        self.file_data_format,
                        self.matrix_type,
                        self.file_freq_unit,
                        refimpedance,
                    ) = parse_format(x)
                elif x[0] == "[":
                    m = re.search(r"\[\s*(.+)\s*\](.+)", x)
                    if m and version == 2:
                        if m.group(1).lower() == "number of ports":
                            self.n_ports = ps = int(m.group(2))
                            if only_port_number:
                                return 1
                        elif m.group(1).lower() == "two-port data order":
                            two_port_data_order = m.group(2).strip()
                        elif m.group(1).lower() == "reference":
                            temp = m.group(2).strip().split()
                            if len(temp) == 1:
                                refimpedance = float(temp[0])
                            elif len(temp) > 1:
                                refimpedance = [float(x) for x in temp]
                            else:
                                print("Error at reference keyword argument!")
                elif x[0] != "!":
                    lines.append(x.split("!")[0].strip())
                else:
                    if x.lower().startswith("! gamma"):
                        gammat = x.lower().replace("!", "").replace("gamma", "").split()
                        while index < len(linesread) - 1:
                            index += 1
                            x = linesread[index].strip()
                            if len(x) == 0:
                                continue
                            if x[0] != "!":
                                index -= 1
                                break
                            else:
                                if "port" in x.lower():
                                    break
                                else:
                                    gammat += x.replace("!", "").strip().split()
                        gammat = np.array(gammat, dtype=float)
                        gammat = gammat[::2] + 1j * gammat[1::2]

                        # will be deleted after testing
                        # gammat = [
                        #     float(gammat[2 * i])
                        #     + 1j * float(gammat[2 * i + 1])
                        #     for i in range(round(len(gammat) / 2))
                        # ]

                        # The reason of the following correction: N-port Gamma
                        # and Impedances comments are exported in the Driven
                        # Terminal mode as NxN while in Modal mode there are
                        # exported as 1xN.
                        # (https://github.com/scikit-rf/scikit-rf/issues/354)
                        if len(gammat) == ps**2:
                            # gammat = [gammat[i * i - 1] for i in range(1, ps + 1)]
                            gammat = gammat[[i * i - 1 for i in range(1, ps + 1)]]
                        gammas.append(gammat)

                    if x.lower().startswith("! port impedance"):
                        tempportimp = (
                            x.lower()
                            .replace("!", "")
                            .replace("port impedance", "")
                            .strip()
                            .split()
                        )
                        while index < len(linesread) - 1:
                            index = index + 1
                            x = linesread[index].strip()
                            if len(x) == 0:
                                continue
                            if x[0] != "!":
                                index = index - 1
                                break
                            else:
                                tempportimp += x.replace("!", "").strip().split()
                        tempportimp = [
                            float(tempportimp[2 * i])
                            + 1j * float(tempportimp[2 * i + 1])
                            for i in range(round(len(tempportimp) / 2))
                        ]

                        # The reason of the following correction: N-port Gamma
                        # and Impedances comments are exported in the Driven
                        # Terminal mode as NxN while in Modal mode there are
                        # exported as 1xN.
                        # (https://github.com/scikit-rf/scikit-rf/issues/354)
                        if len(tempportimp) == ps**2:
                            tempportimp = [
                                tempportimp[i * i - 1] for i in range(1, ps + 1)
                            ]
                        imps.append(tempportimp)
            index += 1

        # will be deleted after testing
        # if len(gammas) > 0:
        #     # self.gammas = np.array([[arr[i] for arr in gammas] for i in range(ps)])
        #     self.gammas = np.array(gammas).T
        # else:
        #     self.gammas = np.array([])
        self.gammas = np.vstack(gammas).T if gammas else np.array([])

        datalar = np.array((" ".join(lines)).split(), dtype=np.float64)
        k = 2 * ps**2 + 1
        nop = len(datalar) // k  # number of frequencies
        datalar = datalar[: (nop * k)]
        datalar.shape = nop, k

        # frequencies should increase monotonically.
        # this step is to omit noise and other data after S-parameters data.
        c = [1 + cmp(datalar[i, 0], datalar[i + 1, 0]) for i in range(nop - 1)]

        if 1 in c:
            nop = c.index(1)
        if 2 in c:
            nop = min(nop, c.index(2))

        self.freqs = datalar[:, 0] * fcoef[self.file_freq_unit]
        data: np.ndarray[np.complex128] = np.zeros((nop, ps**2), dtype=np.complex128)

        if self.file_data_format == "RI":
            data = datalar[:nop, 1::2] + datalar[:nop, 2::2] * 1j
            # will be deleted after testing
            # for i in range(ps**2):
            #     data[:, i] = datalar[:nop, 2 * i + 1] + datalar[:nop, 2 * i + 2] * 1j

        elif self.file_data_format == "DB":
            data = 10 ** (datalar[:nop, 1::2] / 20.0) * np.exp(
                1j * datalar[:nop, 2::2] * np.pi / 180
            )
            # will be deleted after testing
            # for i in range(ps**2):
            #     data[:, i] = 10 ** (datalar[:nop, 2 * i + 1] / 20.0) * np.exp(
            #         1j * datalar[:nop, 2 * i + 2] * np.pi / 180
            #     )
        else:
            data = datalar[:nop, 1::2] * np.exp(1j * datalar[:nop, 2::2] * np.pi / 180)
            # will be deleted after testing
            # for i in range(ps**2):
            #     data[:, i] = datalar[:nop, 2 * i + 1] * np.exp(
            #         1j * datalar[:nop, 2 * i + 2] * np.pi / 180
            #     )

        if ps == 2:
            if (version == 1) or ((version == 2) and two_port_data_order == "21_12"):
                data[:, 2], data[:, 1] = data[:, 1], data[:, 2].copy()

        if refimpedance is None:
            if len(imps) == 0:
                self.refimpedance = [50.0] * ps
            else:
                self.refimpedance = [[arr[i] for arr in imps] for i in range(ps)]
        else:
            if self.matrix_type != "S" and version == 1:
                data = data * refimpedance
                self.refimpedance = [50.0] * ps
            elif isinstance(refimpedance, list):  # read from [Reference] keyword
                self.refimpedance = refimpedance
            else:
                self.refimpedance = [refimpedance] * ps

        if self.matrix_type == "S":
            self.sdata = data
        elif self.matrix_type == "Z":
            self.zdata = data
            self.calc_syz("Z")
        elif self.matrix_type == "Y":
            self.ydata = data
            self.calc_syz("Y")
        elif self.matrix_type == "H":
            self.hdata = data
            self.calc_yz("H")
            self.calc_syz("Y")
        elif self.matrix_type == "G":
            self.gdata = data
            self.calc_yz("G")
            self.calc_syz("Y")
        return 1

    def Ffunc(self, imp):
        """
        Calculates F-matrix in a, b definition of S-parameters. For internal use of the library.

                .. math::
                    a=F(V+Z_rI)

                    b=F(V-Z_r^*I)

        Args:
            imp (numpy.ndarray): Zref, Reference impedance array for which includes the reference impedance for each port.

        Returns:
            numpy.matrix: F-Matrix
        """
        smallest_number = np.finfo(np.complex128).smallest_normal
        if self.smatrix_type == 1:
            F = np.matrix(np.diag(np.sqrt((0.25 / (abs(imp.real) + smallest_number)))))
        elif self.smatrix_type == 2:
            F = np.matrix(np.diag(np.sqrt(abs(imp.real)) / 2 / abs(imp)))
        elif self.smatrix_type == 3:
            F = np.matrix(np.diag(np.sqrt(0.25 / imp)))
        return F

    def calc_yz(self, input="H"):
        """
        This function calculates Y- and Z-Matrix data from an input
        matrix type.

        Args:
            input: Matrix type to be used as input. This should be H or G. Default is H.

        Returns:
            None
        """
        if self.n_ports != 2:
            print("Number of ports should be 2!")
            return 0
        ns = len(self.freqs)
        if self.ydata.shape != (ns, 4):
            ydata = np.ones((ns, 4), dtype=complex)
            zdata = np.ones((ns, 4), dtype=complex)
        if input == "H":
            hdata = self.hdata
            for i in range(ns):
                Hm = np.matrix(hdata[i, :]).reshape(2, 2)
                Ym = network.h2y(Hm)
                Zm = Ym.I
                ydata[i, :] = Ym.reshape(4)
                zdata[i, :] = Zm.reshape(4)
        elif input == "G":
            gdata = self.gdata
            for i in range(ns):
                Hm = np.matrix(gdata[i, :]).reshape(2, 2).I
                Ym = network.h2y(Hm)
                Zm = Ym.I
                ydata[i, :] = Ym.reshape(4)
                zdata[i, :] = Zm.reshape(4)
        self.ydata = ydata
        self.zdata = zdata

    def calc_s(self, input: str = "H", impedance: float = 50.0) -> None:
        """
        This function calculates S-Matrix data from an in put
        matrix type. Works only for real reference impedance.

        Args:
            input: Matrix type to be used as input. Default is H.
            impedance: Real reference impedance for all ports for the
                calculated S-Matrix. Network's reference impedance is
                set to this value for all ports and frequencies. Unit
                is Ohm. Default is 50.

        Returns:
            None
        """
        if self.n_ports != 2:
            print("Number of ports should be 2!")
            return 0
        ns = len(self.freqs)
        if self.sdata.shape != (ns, 4):
            sdata = np.ones((ns, 4), dtype=complex)
        self.refimpedance = impedance
        if input == "H":
            hdata = self.hdata
            for i in range(ns):
                Hm = np.matrix(hdata[i, :]).reshape(2, 2)
                Sm = network.h2s(Hm, impedance)
                sdata[i, :] = Sm.reshape(4)
        elif input == "G":
            gdata = self.gdata
            for i in range(ns):
                Hm = np.matrix(gdata[i, :]).reshape(2, 2).I
                Sm = network.h2s(Hm, impedance)
                sdata[i, :] = Sm.reshape(4)
        self.sdata = sdata

    def calc_syz(self, input: str = "S", indices: Optional[list] = None) -> None:
        """
        This function, using one of S, Y and Z parameters,
        calculates the other two parameters. Y and Z-matrices
        calculated separately instead of calculating one and taking
        inverse. Because one of them may be undefined for some
        circuits.

        Args:
            input (str, optional): Input parameter type (should be
                S, Y or Z). Defaults to "S".
            indices (list, optional): If given, output matrices are
                calculated only at the indices given by this list.
                If it is None, then output matrices are calculated
                at all frequencies. Defaults to None.

        """
        if input == "Z" and self.zdata is None:
            print("Z matrix is not calculated before")
            return
        if input == "Y" and self.ydata is None:
            print("Y matrix is not calculated before")
            return
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        impT = imp.T
        ps = self.n_ports
        ns = len(self.freqs)
        if indices is None:
            indices = list(range(ns))
        I0 = np.matrix(np.eye(ps))
        G = np.matrix(np.zeros((ps, ps), dtype=np.complex128))
        F = np.matrix(np.zeros((ps, ps), dtype=np.complex128))
        if input == "S":
            self.undefinedYindices.clear()
            self.undefinedZindices.clear()
        if input == "S":
            if self.zdata is None:
                self.zdata = np.ones((ns, ps**2), dtype=np.complex128)
            if self.ydata is None:
                self.ydata = np.ones((ns, ps**2), dtype=np.complex128)
            if self.zdata.shape != (ns, ps**2):
                self.zdata = np.ones((ns, ps**2), dtype=np.complex128)
            if self.ydata.shape != (ns, ps**2):
                self.ydata = np.ones((ns, ps**2), dtype=np.complex128)
            sdata = self.sdata
            for i in indices:
                G = np.matrix(np.diag(impT[:][i]))
                F = self.Ffunc(impT[:][i])
                Sm = np.matrix(sdata[i, :]).reshape(ps, ps)
                try:
                    if self.smatrix_type == 1:
                        Ym = F.I * (Sm * G + G.conj()).I * (I0 - Sm) * F
                    else:
                        Ym = F.I * (Sm * G + G).I * (I0 - Sm) * F
                    self.ydata[i, :] = Ym.reshape(ps**2)
                except Exception as e:
                    print(
                        f"{inspect.getframeinfo(inspect.currentframe()).lineno}: {repr(e)}"
                    )
                    print(f"Y-Matrix is undefined at frequency: {self.freqs[i]: f}\n")
                    self.undefinedYindices.add(i)
                    break
                try:
                    if self.smatrix_type == 1:
                        Zm = F.I * (I0 - Sm).I * (Sm * G + G.conj()) * F
                        # Zm=(G+G.conj()).I*F.I*(G*Sm+G.conj())*(I0-Sm).I*F*(G+G.conj())
                        # gives the same result
                    else:
                        Zm = F.I * (I0 - Sm).I * (Sm * G + G) * F
                    self.zdata[i, :] = Zm.reshape(ps**2)
                except Exception as e:
                    print(repr(e))
                    print(f"Z-Matrix is undefined at frequency: {self.freqs[i]: f}\n")
                    self.undefinedZindices.add(i)
                    break

        elif input == "Z":
            zdata = self.zdata
            if self.ydata is None or self.ydata.shape != (ns, ps**2):
                self.ydata = np.ones((ns, ps**2), dtype=np.complex128)
            if self.sdata is None or self.sdata.shape != (ns, ps**2):
                self.sdata = np.ones((ns, ps**2), dtype=np.complex128)
            for i in indices:
                G = np.matrix(np.diag(impT[:][i]))
                F = self.Ffunc(impT[:][i])
                Zm = np.matrix(zdata[i, :]).reshape(ps, ps)
                try:
                    Ym = Zm.I
                    self.ydata[i, :] = Ym.reshape(ps**2)
                except Exception as e:
                    print(
                        f"{inspect.getframeinfo(inspect.currentframe()).lineno}: {repr(e)}"
                    )
                    print(f"Y-Matrix is undefined at frequency: {self.freqs[i]: f}\n")
                    self.undefinedYindices.add(i)
                if self.smatrix_type == 1:
                    Sm = F * (Zm - G.conj()) * (Zm + G).I * F.I
                else:
                    Sm = F * (Zm - G) * (Zm + G).I * F.I
                self.sdata[i, :] = Sm.reshape(ps**2)

        elif input == "Y":
            ydata = self.ydata
            if self.zdata.shape != (ns, ps**2):
                zdata = np.ones((ns, ps**2), dtype=np.complex128)
            if self.sdata.shape != (ns, ps**2):
                sdata = np.ones((ns, ps**2), dtype=np.complex128)
            for i in indices:
                G = np.matrix(np.diag(impT[:][i]))
                F = self.Ffunc(impT[:][i])
                Ym = np.matrix(ydata[i, :]).reshape(ps, ps)
                try:
                    Zm = Ym.I
                    self.zdata[i, :] = Zm.reshape(ps**2)
                except Exception as e:
                    print(
                        f"{inspect.getframeinfo(inspect.currentframe()).lineno}: {repr(e)}"
                    )
                    print(f"Z-Matrix is undefined at frequency: {self.freqs[i]: f}\n")
                    self.undefinedZindices.add(i)
                if self.smatrix_type == 1:
                    Sm = F * (I0 - G.H * Ym) * (I0 + G * Ym).I * F.I
                else:
                    Sm = F * (I0 - G * Ym) * (I0 + G * Ym).I * F.I
                self.sdata[i, :] = Sm.reshape(ps**2)

    def calc_t_eigs(self, port1: int = 1, port2: int = 2) -> None:
        """
        Eigenfunctions and Eigenvector of T-Matrix is calculated. Only power-wave formulation is implemented.

        Args:
            port1 (int): Port-1 for T-Matrix.
            port2 (int): Port-2 for T-Matrix.
        """
        self.s2abcd(port1, port2)
        eigen_values_vectors = []
        for i in range(len(self.freqs)):
            abcd = self.abcddata[i].reshape(2, 2)
            T = network.abcd2t(abcd, [50.0 + 0j, 50.0 + 0j])
            # eigs, eigv = eig(T)
            eigen_values_vectors.append(eig(T))

    def s2t(self): # -> Self:
        """
        Calculate transmission matrix for 2-port networks.

        Returns:
            spfile: SPFILE object
        """
        if self.sdata is None:
            if self.ydata is not None:
                self.calc_syz("Y")
            elif self.zdata is not None:
                self.calc_syz("Z")
            else:
                print("Invalid Matrices - s2t")
        ns = len(self.freqs)
        self.tdata = np.zeros((ns, self.n_ports**2), complex)
        for i in range(ns):
            smatrix = np.matrix(self.sdata[i, :]).reshape(2, 2)
            sm = network.s2t(smatrix)
            self.tdata[i, :] = sm.reshape(4)
        return self

    def sqrt_network(self) -> "spfile":
        """
        Calculate the spfile, when two of which are cascaded, this spfile is obtained.

        Returns:
            spfile: SPFILE object
        """
        from scipy.linalg import sqrtm

        obj = deepcopy(self)
        obj.inplace = 1
        ns = len(obj.freqs)
        obj.tdata = np.zeros((ns, obj.n_ports**2), complex)
        for i in range(ns):
            smatrix = np.matrix(obj.sdata[i, :]).reshape(2, 2)
            sm = network.s2t(smatrix)
            sm1 = sqrtm(sm)
            sm2 = network.t2s(sm1)
            obj.sdata[i, :] = sm2.reshape(4)
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def inverse_2port(self, inplace: int = -1) -> "spfile":
        """
        Take inverse of 2-port data for de-embedding purposes. The reference impedance of the network is not changed.

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: Inverted 2-port spfile
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        imp = obj.refimpedance[:]
        obj.change_ref_impedance(50.0)
        ns = len(obj.freqs)
        for i in range(ns):
            smatrix = np.matrix(obj.sdata[i, :]).reshape(2, 2)
            # sm = network.t2s(network.s2t(smatrix).I)
            abcd = network.s2abcd(smatrix)
            sm = network.abcd2s(abcd.I)
            obj.sdata[i, :] = sm.reshape(4)
        obj.change_ref_impedance(imp)
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def s2abcd(self, port1: int = 1, port2: int = 2) -> NDArray:
        """S-Matrix to ABCD matrix conversion between 2 chosen ports. Other ports are terminated with reference impedances

        Args:
            port1 (int, optional): Index of Port-1. Defaults to 1.
            port2 (int, optional): Index of Port-2. Defaults to 2.

        Returns:
            numpy.matrix: ABCD data. Numpy.matrix of size (ns,4) (ns: number of frequencies). Each row contains (A,B,C,D) numbers in order.
        """
        if self.sdata is None:
            if self.ydata is not None:
                self.calc_syz("Y")
            elif self.zdata is not None:
                self.calc_syz("Z")
            else:
                print("Invalid Matrices - s2t")
        ns = len(self.freqs)
        abcddata = np.ones((ns, 4), dtype=complex)
        tempsp = self.snp2smp([port1, port2], inplace=0)
        tempsp.change_ref_impedance([50.0, 50.0], inplace=1)
        for i in range(ns):
            smatrix = np.matrix(tempsp.sdata[i, :]).reshape(2, 2)
            ABCD = network.s2abcd(smatrix)
            abcddata[i, :] = ABCD.reshape(4)
        self.abcddata = abcddata
        return abcddata

    def z_in(self, port: int = 1, data_format: str = "complex") -> NDArray:
        """Input impedance at port k. All ports are terminated with reference impedances.

        Args:
            port (int, optional): Port number for input impedance. Default is 1.
            data_format (str, optional): Data format of output. Alternatives are "complex", "real", "imag", "mag", "phase", "uphase". Default is "complex".

        Returns:
            numpy.ndarray: Array of impedance values for all frequencies
        """
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        Zr = imp[port - 1]
        T = self.S(port, port)
        if self.smatrix_type == 1:
            Z = (Zr.conj() + Zr * T) / (1 - T)
        else:
            Z = Zr * (1 + T) / (1 - T)
        data_format = data_format.lower()
        return change_format(Z, data_format)

    def z_s_power_wave(
        self, gamma_in: "float|complex|NDArray", port: int = 1
    ) -> NDArray:
        """Source impedance which gives gamma_in input reflection coefficient at specified port according to power-wave definition.

        Args:
            port (int, optional): Port number for input impedance. Default is 1.
            gamma_in (float,complex,ndarray): Required reflection coefficient.

        Returns:
            numpy.ndarray: Array of impedance values for all frequencies
        """
        zin = self.z_in(port, data_format="complex")
        G = gamma_in
        z_s = (np.conj(G) * 2 * np.real(zin) - np.abs(G) ** 2 * zin - np.conj(zin)) / (
            np.abs(G) ** 2 - 1
        )
        return z_s

    def y_in(self, port: int = 1, data_format: str = "complex") -> NDArray:
        """Input admittance at port k. All ports are terminated with reference impedances.

        Args:
            port (int): Port number for input impedance.
            data_format (str, optional): Data format of output. Alternatives are "complex", "real", "imag", "mag", "phase", "uphase". Default is "complex".

        Returns:
            numpy.ndarray: Array of impedance values for all frequencies
        """
        return change_format(1.0 / self.z_in(port), data_format)

    def z_ref(self, port: int = 1, data_format: str = "complex") -> NDArray:
        """Reference impedance at port k.

        Args:
            port (int, optional): Port number for input impedance. Default is 1.
            data_format (str, optional): Data format of output. Alternatives are "complex", "real", "imag", "mag", "phase", "uphase". Default is "complex".

        Returns:
            numpy.ndarray: Array of values for all frequencies
        """
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        return change_format(imp[port - 1], data_format)

    def gamma(self, port: int = 1, data_format: str = "complex") -> NDArray:
        """Propagation constant at port k. It uses the data written into the S-parameter files by HFSS.

        Args:
            port (int, optional): Port number for input impedance. Default is 1.
            data_format (str, optional): Data format of output. Alternatives are "complex", "real", "imag", "mag", "phase", "uphase". Default is "complex".

        Returns:
            numpy.ndarray: Array of values for all frequencies
        """
        return change_format(self.gammas[port - 1], data_format)

    def lambdag(self, port: int = 1, data_format: str = "complex") -> NDArray:
        """Guided wavelength at port k. It uses the data written into the S-parameter files by HFSS.

        Args:
            port (int, optional): Port number for input impedance. Default is 1.
            data_format (str, optional): Data format of output. Alternatives are "complex", "real", "imag", "mag", "phase", "uphase". Default is "complex".

        Returns:
            numpy.ndarray: Array of values for all frequencies
        """
        return change_format(2 * np.pi / np.imag(self.gammas[port - 1]), data_format)

    def z_load(
        self,
        gamma_in: float | NDArray,
        port1: int = 1,
        port2: int = 2,
        freqs_in: Optional[NDArray] = None,
    ) -> NDArray:
        """Calculates termination impedance at port2 that gives gamma_in reflection coefficient at port1.

        Args:
            gamma_in (float,ndarray): Required reflection coefficient.
            port1 (int): Source port.
            port2 (int): Load port.
            freqs_in(np.ndarray, optional): If gamma_in values correspond to frequency points different than the frequencies of this network, these frequencypoints are given by this variable.

        Returns:
            numpy.ndarray: Array of reflection coefficient of termination at port2
        """
        if freqs_in is not None:
            gamma_in = self.interpolate_data(gamma_in, self.freqs, freqsin=freqs_in)
        s11 = self.S(port1, port1)
        s22 = self.S(port2, port2)
        s12 = self.S(port1, port2)
        s21 = self.S(port2, port1)
        gamma_load = (gamma_in - s11) / (s12 * s21 + s22 * (gamma_in - s11))
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        Zr = imp[port2 - 1]
        if self.smatrix_type == 1:
            Z = (Zr.conj() + Zr * gamma_load) / (1 - gamma_load)
        else:
            Z = Zr * (1 + gamma_load) / (1 - gamma_load)
        return Z

    def gmax(self, port1: int = 1, port2: int = 2, dB: bool = True) -> NDArray:
        """Calculates Gmax from port1 to port2. Other ports are terminated with current reference impedances. If dB=True, output is in dB, otherwise it is a power ratio.

        Args:
            port1 (int, optional): Index of input port. Defaults to 1.
            port2 (int, optional): Index of output port. Defaults to 2.
            dB (bool, optional): set True to enable dB output. Defaults to True.

        Returns:
            numpy.ndarray: Array of Gmax values for all frequencies
        """
        obj = deepcopy(self)
        obj.s2abcd(port1, port2)
        ns = len(self.freqs)

        gain = []
        for i in range(ns):
            ABCD = obj.abcddata[i, :].reshape(2, 2)
            St = network.abcd2s(ABCD, 50.0).reshape(4)
            s11, s12, s21, s22 = tuple(flatten(St.tolist()))
            D = s11 * s22 - s12 * s21
            K = (1 - np.abs(s11) ** 2 - np.abs(s22) ** 2 + np.abs(D) ** 2) / np.abs(
                2 * s12 * s21
            )
            g = np.abs(s21) / np.abs(s12) * (K - csqrt(K * K - 1))
            gain = gain + [g]
        gain = np.array(gain)
        if dB:
            return 10 * np.log10(gain)
        else:
            return gain

    def gav(
        self,
        port1: int = 1,
        port2: int = 2,
        ZS: Optional[float | list | NDArray] = None,
        dB: bool = True,
    ) -> NDArray:
        """Available gain from port1 to port2. If dB=True, output is in dB, otherwise it is a power ratio.

            .. math:: G_{av}=\\frac{P_{av,toLoad}}{P_{av,fromSource}}

        Args:
            port1 (int, optional): Index of input port. Defaults to 1.
            port2 (int, optional): Index of output port. Defaults to 2.
            ZS (list or numpy.ndarray, optional): Impedance of input port. Defaults to current reference impedance.
            dB (bool, optional): Enable dB output. Defaults to True.

        Returns:
            numpy.ndarray: Array of Gmax values for all frequencies
        """
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        if not ZS:
            ZS = imp[port1 - 1]
        ZS = np.array(ZS)
        tsp = self.change_ref_impedance(50.0, 0).snp2smp([port1, port2], inplace=0)
        GS = (ZS - 50.0) / (ZS + 50.0)
        s11 = tsp.S(1, 1)
        s12 = tsp.S(1, 2)
        s21 = tsp.S(2, 1)
        s22 = tsp.S(2, 2)
        Gout = s22 + s12 * s21 * GS / (1 - s11 * GS)
        gain = (
            (1 - np.abs(GS) ** 2)
            / np.abs(1 - s11 * GS) ** 2
            * np.abs(s21) ** 2
            / (1 - np.abs(Gout) ** 2)
        )
        if dB:
            return 10 * np.log10(gain)
        else:
            return gain

    def gop(
        self,
        port1: int = 1,
        port2: int = 2,
        ZL: Optional[float | list | NDArray] = None,
        dB: bool = True,
    ) -> NDArray:
        """Operating power gain from port1 to port2 with load impedance of ZL. If dB=True, output is in dB, otherwise it is a power ratio.

            .. math:: G_{op}=\\frac{P_{toLoad}}{P_{toNetwork}}

        Args:
            port1 (int, optional): Index of input port. Defaults to 1.
            port2 (int, optional): Index of output port. Defaults to 2.
            ZL (ndarray or float, optional): Load impedance. Defaults to current port impedance at port2.
            dB (bool, optional): Enable dB output. Defaults to True.

        Returns:
            numpy.ndarray: Array of Gop values for all frequencies
        """
        tsp = self.snp2smp([port1, port2], 0)
        imp = tsp.prepare_ref_impedance_array(tsp.refimpedance)
        if ZL is None:
            ZL = imp[1]
        tsp.change_ref_impedance(50.0, inplace=1)
        s11 = tsp.S(1, 1)
        s12 = tsp.S(1, 2)
        s21 = tsp.S(2, 1)
        s22 = tsp.S(2, 2)
        GammaL = (ZL - 50) / (ZL + 50)
        Gammain = s11 + s12 * s21 * GammaL / (1 - s22 * GammaL)
        gain = (
            1
            / (1 - np.abs(Gammain) ** 2)
            * np.abs(s21) ** 2
            * (1 - np.abs(GammaL) ** 2)
            / np.abs(1 - s22 * GammaL) ** 2
        )

        if dB:
            return 10 * np.log10(gain)
        else:
            return gain

    def gop2(
        self,
        port1: int = 1,
        port2: int = 2,
        ZL: Optional[float | list | NDArray] = None,
        dB: bool = True,
    ) -> NDArray:
        """Operating power gain from port1 to port2 with load impedance of ZL. If dB=True, output is in dB, otherwise it is a power ratio.

            .. math:: G_{op}=\\frac{P_{toLoad}}{P_{toNetwork}}

        Args:
            port1 (int, optional): Index of input port. Defaults to 1.
            port2 (int, optional): Index of output port. Defaults to 2.
            ZL (ndarray or float, optional): Load impedance. Defaults to current port impedance at port2.
            dB (bool, optional): Enable dB output. Defaults to True.

        Returns:
            numpy.ndarray: Array of Gop values for all frequencies
        """
        tsp = self.snp2smp([port1, port2], 0)
        tsp.change_ref_impedance(50.0, inplace=1)
        s11 = tsp.S(1, 1)
        s12 = tsp.S(1, 2)
        s21 = tsp.S(2, 1)
        s22 = tsp.S(2, 2)
        z21 = tsp.Z(2, 1)
        z22 = tsp.Z(2, 2)
        RL = np.real(ZL)
        GammaL = (ZL - 50) / (ZL + 50)
        Gammain = s11 + s12 * s21 * GammaL / (1 - s22 * GammaL)
        Zin = 50 * (1 + Gammain) / (1 - Gammain)
        Rin = np.real(Zin)
        gain = RL / Rin * np.abs(z21 / (z22 + ZL)) ** 2

        if dB is True:
            return 10 * np.log10(gain)
        else:
            return gain

    def conj_match_uncoupled(
        self, ports: Optional[list] = None, inplace: int = -1, noofiters: int = 50
    ) -> "spfile":
        """Sets the reference impedance for given ports as the complex conjugate of output impedance at each port.
        The ports are assumed to be uncoupled. Coupling is taken care of by doing the same operation multiple times.

        Args:
            ports (list,optional): [description]. Defaults to all ports.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. 0 to return a new object, 1 to modify the current object. Defaults to -1.
            noofiters (int, optional): Numberof iterations. Defaults to 50.

        Returns:
            spfile object with new S-parameters
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        if ports is None:
            ports = list(range(1, self.n_ports + 1))
        for _ in range(noofiters):
            imp = list(obj.refimpedance)
            for p in ports:
                imp[p - 1] = np.conj(obj.z_in(p))
            obj.change_ref_impedance(imp)
        return obj

    def Z_conjmatch(self, port1: int = 1, port2: int = 2) -> tuple[complex, complex]:
        """Calculates source and load impedances for simultaneous conjugate match.

        Args:
            port1 (int, optional): [description]. Defaults to 1.
            port2 (int, optional): [description]. Defaults to 2.

        Returns:
            2-tuple of numpy.arrays (GS, GL):
                - GS: Reflection coefficient of Port-1 Impedance
                - GL: Reflection coefficient of Port-2 Impedance
        """
        obj = self.change_ref_impedance(50.0, inplace=0)
        s11, s12, s21, s22 = obj.return_s2p(port1, port2)
        D = s11 * s22 - s12 * s21
        c1 = s11 - D * s22.conj()
        c2 = s22 - D * s11.conj()
        b1 = 1 + np.abs(s11) ** 2 - np.abs(s22) ** 2 - np.abs(D) ** 2
        b2 = 1 + np.abs(s22) ** 2 - np.abs(s11) ** 2 - np.abs(D) ** 2
        GS = b1 / 2 / c1
        bool1 = np.array([2 * (cc > 0) - 1 for cc in b1])
        GS = GS - np.sqrt(b1**2 - 4 * np.abs(c1) ** 2 + 0j) / 2 / c1 * bool1
        GL = b2 / 2 / c2
        bool2 = np.array([2 * (cc > 0) - 1 for cc in b2])
        GL = GL - np.sqrt(b2**2 - 4 * np.abs(c2) ** 2 + 0j) / 2 / c2 * bool2
        ZS = 50.0 * (1 + GS) / (1 - GS)
        ZL = 50.0 * (1 + GL) / (1 - GL)
        return (ZS, ZL)

    def gt(
        self,
        port1: int = 1,
        port2: int = 2,
        ZS: Optional[float | list | NDArray] = None,
        ZL: Optional[float | list | NDArray] = None,
        dB: bool = True,
    ) -> NDArray:
        """This method calculates transducer gain (GT) from port1 to port2. Source and load impedances can be specified independently. If any one of them is not specified, current reference impedance is used for that port. Other ports are terminated by reference impedances. This calculation can also be done using impedance renormalization.

            .. math:: G_{av}=\\frac{P_{load}}{P_{av,fromSource}}

        Args:
            port1 (int, optional): Index of source port. Defaults to 1.
            port2 (int, optional): Index of load port. Defaults to 2.
            dB (bool, optional): Enable dB output. Defaults to True.
            ZS (float, optional): Source impedance. Defaults to 50.0.
            ZL (float, optional): Load impedance. Defaults to 50.0.

        Returns:
            numpy.ndarray: Array of GT values for all frequencies
        """
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        if not ZS:
            ZS = imp[port1 - 1]
        if not ZL:
            ZL = imp[port2 - 1]
        tsp = self.change_ref_impedance(50.0, 0).snp2smp([port1, port2], inplace=0)
        GS = (ZS - 50.0) / (ZS + 50.0)
        GL = (ZL - 50.0) / (ZL + 50.0)
        s11 = tsp.S(1, 1)
        s12 = tsp.S(1, 2)
        s21 = tsp.S(2, 1)
        s22 = tsp.S(2, 2)
        Gout = s22 + s12 * s21 * GS / (1 - s11 * GS)
        gain = (
            (1 - np.abs(GS) ** 2)
            / np.abs(1 - s11 * GS) ** 2
            * np.abs(s21) ** 2
            * (1 - np.abs(GL) ** 2)
            / np.abs(1 - Gout * GL) ** 2
        )
        if dB:
            return 10 * np.log10(gain)
        else:
            return gain

    def loss(
        self,
        port1: int = 1,
        port2: int = 2,
        ZS: Optional[float | list | NDArray] = None,
        ZL: Optional[float | list | NDArray] = None,
        dB: bool = True,
    ) -> NDArray:
        """This method calculates loss (dB-ratio of power loss to input power) from port1 to port2. Source and load impedances can be specified independently. If any one of them is not specified, current reference impedance is used for that port. Other ports are terminated by reference impedances. This calculation can also be done using impedance renormalization.

        Args:
            port1 (int, optional): Index of source port. Defaults to 1.
            port2 (int, optional): Index of load port. Defaults to 2.
            dB (bool, optional): Enable dB output. Defaults to True.
            ZS (float, optional): Source impedance. Defaults to 50.0.
            ZL (float, optional): Load impedance. Defaults to 50.0.

        Returns:
            numpy.ndarray: Array of loss values for all frequencies
        """
        imp = self.prepare_ref_impedance_array(self.refimpedance)
        if not ZS:
            ZS = imp[port1 - 1]
        if not ZL:
            ZL = imp[port2 - 1]
        tsp = self.change_ref_impedance(50.0, 0).snp2smp([port1, port2], inplace=0)
        tsp.change_ref_impedance([ZS, ZL], inplace=1)
        s21m = tsp.S(2, 1, "mag")
        loss = (1.0 - s21m**2)
        return 10*np.log10(loss)

    def interpolate_data(
        self,
        datain: list | NDArray,
        freqs: list | NDArray,
        freqsin: Optional[list | NDArray] = None,
        interptype: str = "spline",
    ) -> NDArray:
        """Calculate new data corresponding to new frequency points
        *freqs* by interpolation from original data corresponding to
        current frequency points of the network.

        Args: data (numpy.ndarray or list): Original data specified at
            current frequency points of the network.
            freqs (numpy.ndarray or list): New frequency list.
            freqsin (numpy.ndarray or list): Input frequency list which datain
            corresponds to. If None, own freqs attribute of spfile
            object is used.
            interptype(str, optional): Type of interpolation, linear or spline. Default is spline.

        Returns:
            numpy.ndarray: New data corresponding to *freqs*

        """
        data = np.asarray(datain)

        if freqsin is None:
            freqsin = self.freqs

        if "scipy.interpolate" in sys.modules and not interptype.lower().startswith(
            "lin"
        ):
            if np.iscomplexobj(data):
                fnewdatar = scipy.interpolate.CubicSpline(
                    freqsin, np.real(data), extrapolate=True
                )
                fnewdatai = scipy.interpolate.CubicSpline(
                    freqsin, np.imag(data), extrapolate=True
                )
                return fnewdatar(freqs) + 1j * fnewdatai(freqs)
            else:
                fnew = scipy.interpolate.CubicSpline(freqsin, data, extrapolate=True)
                return fnew(freqs)

        else:
            if np.iscomplexobj(data):
                return np.interp(freqs, freqsin, np.real(data)) + 1j * np.interp(
                    freqs, freqsin, np.imag(data)
                )
            else:
                return np.interp(freqs, freqsin, data)

    def return_s2p(self, port1: int = 1, port2: int = 2, **kwargs) -> tuple:
        """Return 2-port S-parameters tuple between port1- and port-2."""

        s11 = self.S(port1, port1, "COMPLEX", **kwargs)
        s12 = self.S(port1, port2, "COMPLEX", **kwargs)
        s21 = self.S(port2, port1, "COMPLEX", **kwargs)
        s22 = self.S(port2, port2, "COMPLEX", **kwargs)
        return s11, s12, s21, s22

    def stability_factor_mu1(self, port1: int = 1, port2: int = 2, **kwargs):
        """Calculates :math:`\mu_1` stability factor, from port1 to port2. Other ports are terminated with reference impedances.

        Args:
            port1 (int, optional): Index of source port. Defaults to 1.
            port2 (int, optional): Index of load port. Defaults to 2.

        Returns:
            numpy.ndarray: Array of stability factor for all frequencies
        """
        s11, s12, s21, s22 = self.return_s2p(port1, port2, **kwargs)

        d = s11 * s22 - s12 * s21
        mu1 = (1.0 - abs(s11) ** 2) / (abs(s22 - d * s11.conjugate()) + abs(s21 * s12))
        return mu1

    def stability_factor_mu2(self, port1: int = 1, port2: int = 2, **kwargs):
        """Calculates :math:`\mu_2` stability factor, from port1 to port2. Other ports are terminated with reference impedances.

        Args:
            port1 (int, optional): Index of source port. Defaults to 1.
            port2 (int, optional): Index of load port. Defaults to 2.

        Returns:
            numpy.ndarray: Array of stability factor for all frequencies
        """
        s11, s12, s21, s22 = self.return_s2p(port1, port2, **kwargs)

        d = s11 * s22 - s12 * s21
        mu2 = (1.0 - abs(s22) ** 2) / (abs(s11 - d * s22.conj()) + abs(s21 * s12))
        return mu2

    def stability_factor_k(self, port1: int = 1, port2: int = 2, **kwargs):
        """Calculates *k* stability factor, from port1 to port2. Other ports are terminated with reference impedances.

        Args:
            port1 (int, optional): Index of source port. Defaults to 1.
            port2 (int, optional): Index of load port. Defaults to 2.
            freqs (numpy.ndarray or list, optional): New frequency list if the requested frequency points are different than the network's.
            smoothing (int, optional): Width of smoothing window if smoothing is requested.

        Returns:
            numpy.ndarray: Array of stability factor for all frequencies
        """
        s11, s12, s21, s22 = self.return_s2p(port1, port2, **kwargs)

        d = s11 * s22 - s12 * s21
        K = (1 - abs(s11) ** 2 - abs(s22) ** 2 + abs(d) ** 2) / (2 * abs(s21 * s12))
        return K

    def change_ref_impedance(
        self,
        Znewinput: float | list,
        port_numbers: Optional[list[int]] = None,
        inplace: int = -1,
    ) -> "spfile":
        """Changes reference impedance and re-calculates S-parameters.

        Args:
            Znew (float or list): New Reference Impedance. Its type can be:
                - float: In this case Znew value is used for all ports
                - list: In this case each element of this list is assgined to different ports in order as reference impedance. Length of *Znew* should be equal to number of ports. If an element of the list is None, then the reference impedance for corresponding port is not changed.
            port_numbers (list): List of port numbers to apply each element in Znew. None (default) means application to all ports. In this case Znew should be array with n_ports size or a single element.

        Returns:
            spfile: The spfile object with new reference impedance
        """
        Znew = deepcopy(Znewinput)

        # this is just for old code using the old interface. Argument given for inplace
        # without the keyword can be interpreted wrongly as port_numbers
        if isinstance(port_numbers, int):
            inplace = port_numbers
            port_numbers = None

        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        if port_numbers is None:
            port_numbers = list(range(1, obj.n_ports + 1))
        Zimps = deepcopy(obj.refimpedance)
        if isinstance(Znew, (list, np.ndarray)):
            for i in range(len(Znew)):
                if Znew[i] is not None:
                    try:
                        Zimps[port_numbers[i] - 1] = Znew[i]
                    except TypeError:
                        Zimps = [Zimps] * self.n_ports
                        Zimps[port_numbers[i] - 1] = Znew[i]
        else:
            for p in port_numbers:
                try:
                    Zimps[p - 1] = Znew
                except TypeError:
                    Zimps = [Zimps] * self.n_ports
                    Zimps[p - 1] = Znew
        imp = obj.prepare_ref_impedance_array(obj.refimpedance)
        impT = imp.T
        impnew = obj.prepare_ref_impedance_array(Zimps)
        impnewT = impnew.T
        ps = obj.n_ports
        identity = np.matrix(np.eye(ps))
        smallest_number = np.finfo(np.complex128).smallest_normal
        for i in range(len(obj.freqs)):
            if obj.smatrix_type == 1:
                G = np.matrix(
                    np.diag(
                        (impnewT[:][i] - impT[:][i])
                        / (impnewT[:][i] + impT[:][i].conj() + smallest_number)
                    )
                )
                F = obj.Ffunc(impT[:][i])
                Fnew = obj.Ffunc(impnewT[:][i])
                A = Fnew.I * F * (identity - G.conj())
                S = np.matrix(obj.sdata[i, :]).reshape(ps, ps)
                C1 = S - G.conj()
                C2 = (identity - G * S).I
                Snew = A.I * C1 * C2 * A.conj()
            else:  # TODO: Should be derived, tried and tested
                G = np.matrix(
                    np.diag(
                        (impnewT[:][i] - impT[:][i]) / (impnewT[:][i] + impT[:][i])
                        + smallest_number
                    )
                )
                F = obj.Ffunc(impT[:][i])
                Fnew = obj.Ffunc(impnewT[:][i])
                A = Fnew.I * F * (identity - G)
                S = np.matrix(obj.sdata[i, :]).reshape(ps, ps)
                C1 = S - G
                C2 = (identity - G * S).I
                Snew = A.I * C1 * C2 * A
            obj.sdata[i, :] = Snew.reshape(ps**2)

        # if isinstance(Znew, (complex, float, int)):
        #     obj.refimpedance = np.ones(ps, dtype=complex) * Znew
        # else:
        #     obj.refimpedance = deepcopy(Znew)
        obj.refimpedance = Zimps

        return obj

    def prepare_ref_impedance_array(self, imparray: Optional[list] = None) -> NDArray:
        """Turns reference impedance array which is composed of numbers,arrays, functions or 1-ports to numerical array which is composed of numbers and arrays. It is made sure that :math:`Re(Z)\neq 0`. Mainly for internal use.

        Args:
            imparray (list, optional): List of impedance array. Default is None.

        Returns:
            numpy.ndarray: Calculated impedance array
        """
        newarray = []
        if imparray is None:
            imparray = self.refimpedance
        if isinstance(imparray, (float, complex, int)):
            imparray = [imparray] * self.n_ports
        for i in range(self.n_ports):
            if isinstance(imparray[i], spfile):
                # imparray[i].calc_syz("S")
                # newarray.append(np.array([x+(x.real==0)*1e-8 for x in imparray[i].data_array(data_format="COMPLEX",syz="Z",i=1,j=1, frequencies=self.freqs) ]))
                temp_spfile = imparray[i].change_ref_impedance(50.0, inplace=0)
                gamma = temp_spfile.data_array(
                    data_format="COMPLEX", M="S", i=1, j=1, freqs=self.freqs
                )
                Zin = 50.0 * (1.0 + gamma) / (1.0 - gamma)
                newarray.append(np.array([x + (x.real == 0) * 1e-8 for x in Zin]))
            elif inspect.isfunction(imparray[i]):
                newarray.append(
                    np.array(
                        [x + (x.real == 0) * 1e-8 for x in imparray[i](self.freqs)]
                    )
                )
            elif isinstance(imparray[i], (float, complex, int)):
                newarray.append(
                    np.ones(len(self.freqs))
                    * (imparray[i] + (imparray[i].real == 0) * 1e-8)
                )
            elif isinstance(imparray[i], (list, np.ndarray)):
                newarray.append(np.array(imparray[i]))
        return np.array(newarray)

    def impulse_response(
        self,
        i: int = 2,
        j: int = 1,
        dc_interp: int = 1,
        dc_value: float = 0.0,
        max_time_step: float = 1.0,
        freq_res_coef: float = 1.0,
        window_name: str = "blackman",
    ) -> tuple:
        """Calculates impulse response of :math:`S_{i j}`

        Args:
            i (int, optional): Port-1. Defaults to 2.
            j (int, optional): Port-2. Defaults to 1.
            dc_interp (int, optional): If 1, add DC point to interpolation. Defaults to 1.
            dc_value (float, optional): dc_value to be used at interpolation if *dc_interp=0*. Defaults to 0.0. This value is appended to :math:`S_{i j}` and the rest is left to interpolation in *data_array* function.
            max_time_step (float, optional): Not used for now. Defaults to 1.0.
            freq_res_coef (float, optional): Coeeficient to increase the frequency resolution by interpolation. Defaults to 1.0 (no interpolation).
            window (str, optional): Windows function to prevent ringing. Defaults to "blackman". Other windows will be added later.

        Returns:
            9-tuple: The elements of the tuple are the following in order:
                1. Raw frequency data used as input
                2. Window array
                3. Time array
                4. Time-Domain Waveform of Impulse Response
                5. Time-Domain Waveform of Impulse Input
                6. Time step
                7. Frequency step
                8. Size of input array
                9. Max Value of Impulse Input
        """

        nn = int(
            freq_res_coef
            * self.freqs[-1]
            / (self.freqs[-1] - self.freqs[0])
            * len(self.freqs)
        )  # data en az kac noktada temsil edilecek
        fmax = self.freqs[-1]
        # Frequency step
        df = self.freqs[-1] / (nn)

        # Generate nn frequency points starting from df/2 and ending at fmax with df spacing
        nfdata = np.linspace((df), self.freqs[-1], nn)
        # Get complex data in frequency domain for positive frequencies
        rawdata = self.data_array(
            data_format="COMPLEX",
            M="S",
            i=i,
            j=j,
            freqs=nfdata,
            DCInt=dc_interp,
            DCValue=dc_value,
        )

        # Handle negative frequencies, Re(-w)=Re(w),Im(-w)=-Im(w), and prepare data array for ifft
        # Zero padding on frequency data to obtain a smooth time-domain plot
        N = 2 ** (int((np.log10(nn) / np.log10(2.0))) + 10)
        data = np.zeros(N, dtype=complex)
        data[0] = dc_value
        data[1 : (nn + 1)] = rawdata[:]
        data[(N - nn) : (N)] = [x.conj() for x in rawdata[::-1]]
        #   Extrapolate to upper frequencies (Best to avoid)
        #   Windowing to mitigate sudden spectral data change at high frequency side
        # window= get_window(Window,2*nn+1)
        window = blackman_window(2 * nn + 1)
        # window=scipy.signal.get_window("blackman",2*nn+1)
        datawindow = np.zeros(N, dtype=complex)
        datawindow[1 : (nn + 1)] = window[nn + 1 :]
        datawindow[N - nn :] = window[:nn]
        #   IFFT
        F_data = np.fft.ifft(data * datawindow)
        #   Normalization with impulse response by calculating amplitude of impulse
        #   response assuming the frequency coefficients of 1.
        data = np.zeros(N, dtype=complex)
        data[: (nn + 1)] = 1.0
        data[N - nn :] = 1.0
        vin_time = np.fft.ifft(data * datawindow)
        Norm = np.max(np.real(vin_time[0]))
        vin_time = vin_time / Norm
        F_data = F_data / Norm
        #   Determine time step
        dt = 1.0 / N / df
        #   Generate Time Axis
        shift = int(5.0 / fmax / dt)
        shift = 0
        # vin_time=np.concatenate((vin_time[-shift:],vin_time[:N-shift]))
        # F_data=np.concatenate((F_data[-shift:],F_data[:N-shift]))
        timeline = np.linspace(-shift * dt, dt * (N - 1) - shift * dt, N)
        return (rawdata, window, timeline, F_data, vin_time, dt, df, N, Norm)

    def impulse_response_banded(
        self,
        i: int = 2,
        j: int = 1,
        dc_interp: int = 1,
        dc_value: float = 0.0,
        max_time_step: float = 1.0,
        freq_res_coef: float = 1.0,
        window_name: str = "blackman",
    ):
        """Calculates impulse response of :math:`S_{i j}`

        Args:
            i (int, optional): Port-1. Defaults to 2.
            j (int, optional): Port-2. Defaults to 1.
            dc_interp (int, optional): If 1, add DC point to interpolation. Defaults to 1.
            dc_value (float, optional): dc_value to be used at interpolation if *dc_interp=0*. Defaults to 0.0. This value is appended to :math:`S_{i j}` and the rest is left to interpolation in *data_array* function.
            max_time_step (float, optional): Not used for now. Defaults to 1.0.
            freq_res_coef (float, optional): Coeeficient to increase the frequency resolution by interpolation. Defaults to 1.0 (no interpolation).
            window_name (str, optional): Windows function to prevent ringing. Defaults to "blackman". Other windows will be added later.

        Returns:
            9-tuple: The elements of the tuple are the following in order:
                1. Raw frequency data used as input
                2. Window array
                3. Time array
                4. Time-Domain Waveform of Impulse Response
                5. Time-Domain Waveform of Impulse Input
                6. Time step
                7. Frequency step
                8. Size of input array
                9. Max Value of Impulse Input
        """

        nn = int(
            freq_res_coef
            * self.freqs[-1]
            / (self.freqs[-1] - self.freqs[0])
            * len(self.freqs)
        )  # data en az kac noktada temsil edilecek
        ns = int(
            freq_res_coef
            * self.freqs[0]
            / (self.freqs[-1] - self.freqs[0])
            * len(self.freqs)
        )  # data en az kac noktada temsil edilecek
        fmax = self.freqs[-1]
        # Frequency step
        df = self.freqs[-1] / (nn)

        # Generate nn frequency points starting from df/2 and ending at fmax with df spacing
        # nfdata=np.linspace((df),self.freqs[-1],nn)
        nfdata = np.linspace(self.freqs[0], self.freqs[-1], nn - ns)
        # Get complex data in frequency domain for positive frequencies
        rawdata = self.data_array(
            data_format="COMPLEX",
            M="S",
            i=i,
            j=j,
            freqs=nfdata,
            DCInt=dc_interp,
            DCValue=dc_value,
        )

        # Handle negative frequencies, Re(-w)=Re(w),Im(-w)=-Im(w), and prepare data array for ifft
        # Zero padding on frequency data to obtain a smooth time-domain plot
        N = 2 ** (int((np.log10(nn) / np.log10(2.0))) + 10)
        dataout = np.zeros(N, dtype=complex)
        dataout[0] = dc_value
        dataout[(ns + 1) : (nn + 1)] = rawdata[:]
        dataout[(N - nn) : (N - ns)] = [x.conj() for x in rawdata[::-1]]
        #   Extrapolate to upper frequencies (Best to avoid)
        #   Windowing to mitigate sudden spectral data change at high frequency side
        # window= get_window(Window,2*nn+1)
        # window= blackman_window(2*(nn-ns)+1)
        # window=scipy.signal.get_window("blackman",2*nn+1)
        # window=scipy.signal.tukey(2*(nn-ns)+1,0.5)
        # window=scipy.signal.tukey(2*(nn-ns)+1,0.5,False)
        window = scipy.signal.tukey((nn - ns), 0.5, False)
        # window = np.concatenate(window[::-1]+window[1:])
        datawindow = np.zeros(N, dtype=complex)
        # datawindow[1+ns:(nn+1)] = window[nn-ns+1:]
        # datawindow[N-nn:-ns] = window[:nn-ns]
        datawindow[1 + ns : (nn + 1)] = window[:]
        datawindow[N - nn : -ns] = window[:]
        #   IFFT
        freq_spectrum = np.fft.ifft(dataout * datawindow)
        #   Normalization with impulse response by calculating amplitude of impulse
        #   response assuming the frequency coefficients of 1.
        datain = np.zeros(N, dtype=complex)
        datain[1 + ns : (nn + 1)] = 1.0
        datain[N - nn : -ns] = 1.0
        vin_time = np.fft.ifft(datain * datawindow)
        norm = np.max(np.real(vin_time))
        vin_time = vin_time / norm
        freq_spectrum = freq_spectrum / norm
        #   Determine time step
        dt = 1.0 / N / df
        #   Generate Time Axis
        shift = int(5.0 / fmax / dt)
        shift = 0

        # vin_time=np.concatenate((vin_time[-shift:],vin_time[:N-shift]))
        # freq_spectrum=np.concatenate((freq_spectrum[-shift:],freq_spectrum[:N-shift]))
        timeline = np.linspace(-shift * dt, dt * (N - 1) - shift * dt, N)
        return (
            datain,
            dataout,
            datawindow,
            rawdata,
            window,
            timeline,
            freq_spectrum,
            vin_time,
            dt,
            df,
            N,
            norm,
        )

    def __sub__(self, SP2: "spfile") -> "spfile":
        """
        Implements SP1-SP2. Deembeds SP2 from port-2 of SP1. Port ordering is as follows:
        (1)-SP1-(2)---(1)-SP2-(2)
        SP1 is the instance caling this function (self).

        Args:
            SP2 (spfile): Deembedded spfile network

        Returns:
            spfile: The resulting of deembedding process
        """
        if self.n_ports != 2 or SP2.n_ports != 2:
            print("Both networks should be two-port")
            return 0
        sonuc = deepcopy(self)
        refimp_port1 = sonuc.refimpedance[0]
        SP2_local = SP2.set_frequency_points(sonuc.freqs, inplace=0)
        refimp_port2 = SP2_local.refimpedance[1]
        sonuc.change_ref_impedance(50.0)
        SP2_local.change_ref_impedance(50.0)
        sonuc.s2abcd()
        SP2_local.s2abcd()
        for i in range(len(sonuc.freqs)):
            abcd1 = np.matrix(sonuc.abcddata[i].reshape(2, 2))
            abcd2 = np.matrix(SP2_local.abcddata[i].reshape(2, 2))
            abcd = abcd1 * abcd2.I
            s = network.abcd2s(abcd, 50.0)
            sonuc.abcddata[i] = abcd.reshape(4)
            sonuc.sdata[i] = s.reshape(4)
        sonuc.change_ref_impedance([refimp_port1, refimp_port2])
        sonuc.tdata = None
        sonuc.ydata = None
        sonuc.zdata = None
        return sonuc

    def __neg__(self) -> "spfile":
        """
        Calculates an spfile object for two-port networks which is the inverse of this network. This is used to use + and - signs to cascade or deembed 2-port blocks.

        Returns:
            spfile:
                1. *None* if number of ports is not 2.
                2. *spfile* which is the inverse of the spfile object operated on.
        """
        if self.n_ports != 2:
            print("Network should be two-port")
            return None
        output = deepcopy(self)
        output.inplace = 1
        output.inverse_2port()
        return output

    def __add__(self, SP2: "spfile") -> "spfile":
        """
        Implements SP1+SP2. Cascades port-1 of SP2 to port-2 of SP1. Port ordering is shown in the following diagram. Reference impedances of original ports (port-1 of SP1 and port-2 of SP2) are preserved.

            .. ditaa::

                   +-------+      +-------+
                  1|       |2    1|       |2
               1---+  SP1  +------+  SP2  +---2
                   |       |      |       |
                   +-------+      +-------+

        SP1 is *self*.

        Args:
            SP2 (spfile): Appended spfile network

        Returns:
            spfile: The result of cascade of 2 networks
        """
        if self.n_ports != 2 or SP2.n_ports > 2:
            print(
                "Left network should have two ports and the right network should have maximum two ports!"
            )
            return 0
        sonuc = deepcopy(self)
        sonuc.inplace = 1
        refimp_port1 = sonuc.refimpedance[0]
        if len(sonuc.freqs) > len(SP2.freqs):
            print(
                "Number of frequency points of first network is larger than second network's!"
            )
        SP2_local = SP2.set_frequency_points(sonuc.freqs, inplace=0)
        if SP2.n_ports == 1:
            SP2_local.sdata = np.concatenate(
                [SP2_local.sdata, np.ones((len(SP2_local.freqs), 3)) * 0.00001], axis=1
            )
            SP2_local.n_ports = 2
            SP2_local.port_names.append("port-2")
            if not hasattr(SP2_local.refimpedance, "__iter__"):
                SP2_local.refimpedance = [SP2_local.refimpedance, 50.0]
            else:
                SP2_local.refimpedance = [SP2_local.refimpedance[0], 50.0]
        refimp_port2 = SP2_local.refimpedance[1]
        sonuc.change_ref_impedance(50.0)
        print(SP2_local.refimpedance)
        SP2_local.change_ref_impedance(50.0)
        sonuc.s2abcd()
        SP2_local.s2abcd()
        for i in range(len(sonuc.freqs)):
            abcd1 = np.matrix(sonuc.abcddata[i].reshape(2, 2))
            abcd2 = np.matrix(SP2_local.abcddata[i].reshape(2, 2))
            abcd = abcd1 * abcd2
            s = network.abcd2s(abcd, 50.0)
            sonuc.abcddata[i] = abcd.reshape(4)
            sonuc.sdata[i] = s.reshape(4)
        sonuc.change_ref_impedance([refimp_port1, refimp_port2])
        sonuc.zdata = None
        sonuc.ydata = None
        sonuc.tdata = None
        if SP2.n_ports == 1:
            sonuc.snp2smp([1])
        return sonuc

    def check_passivity(self) -> tuple[list[int], NDArray, list]:
        """
        This method determines the frequencies and frequency indices at which the network is not passive.
        Reference: Fast Passivity Enforcement of S-parameter Macromodels by Pole Perturbation.pdf
        For a better discussion: "S-parameter Quality Metrics (Yuriy Shlepnev)"

        Returns:
            3-tuple of lists: For non-passive frequencies (indices, frequencies, eigenvalues)
        """
        indices = []  # frequency indices at which the network is non-passive
        eigenvalues = []
        ps = self.n_ports
        for i in range(len(self.freqs)):
            smatrix = np.matrix(self.sdata[i, :]).reshape(ps, ps)
            tempmatrix = smatrix.H * smatrix
            eigs, _ = eig(tempmatrix)
            if np.max(np.abs(eigs)) > 1:
                indices.append(i)
                eigenvalues.append(sorted(eigs))
        return indices, self.freqs[indices], eigenvalues

    def restore_passivity(self, inplace: int = -1) -> "spfile":
        """
        Make the network passive by minimum modification.
        Reference: Fast and Optimal Algorithms for Enforcing Reciprocity, Passivity and Causality in S-parameters.pdf

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: Passive network object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        frequencies = []  # non-passive frequency points
        indices = []  # non-passive frequency indices
        indices, frequencies, eigenvalues = self.check_passivity()
        ps = obj.n_ports
        for i in indices:
            smatrix = np.matrix(obj.sdata[i, :]).reshape(ps, ps)
            P, D, Q = np.linalg.svd(smatrix)
            dS = (
                P
                @ np.diag([(np.abs(x) - 1.0) * (np.abs(x) > 0) for x in eigenvalues[i]])
                @ Q
            )
            smatrix = smatrix - dS
            obj.sdata[i, :] = smatrix.reshape(ps**2)
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def restore_passivity2(self) -> None:
        """**Obsolete**
        This method is used to make the minimum possible modification to the S-parameters to make them passive.
        Reference:
        Restoration of Passivity In S-parameter Data of Microwave Measurements.pdf
        """
        _, indices = self.check_passivity()
        t = self.n_ports**2
        c = np.zeros(2 * t, np.float32)
        ps = self.n_ports
        temp = []
        sdata = self.sdata
        temp.append(np.matrix("[1,0;0,0]").astype(complex))
        temp.append(np.matrix("[1j,0;0,0]").astype(complex))
        temp.append(np.matrix("[0,1;0,0]").astype(complex))
        temp.append(np.matrix("[0,1j;0,0]").astype(complex))
        temp.append(np.matrix("[0,0;1,0]").astype(complex))
        temp.append(np.matrix("[0,0;1j,0]").astype(complex))
        temp.append(np.matrix("[0,0;0,1]").astype(complex))
        temp.append(np.matrix("[0,0;0,1j]").astype(complex))
        xvar = [1.0 for y in range(2 * t)]
        smatrix = np.matrix(np.eye(ps), dtype=complex)
        perturbation = np.zeros((ps, ps), dtype=complex)
        for index in indices:
            for y in range((ps) ** 2):
                p = sdata[index, y]
                smatrix[(y / ps), y % ps] = p

            while 1:
                tempmatrix = np.matrix(np.eye(ps).astype(complex)) - smatrix.H * smatrix
                eigs, eigv = eig(tempmatrix)
                eigsl, eigvl = eig(tempmatrix.T)
                eigvl = eigvl.conjugate()
                dizi = [i for i in range(len(eigs)) if eigs[i].real < 0]
                if len(dizi) == 0:
                    break
                v = np.asmatrix(eigvl[:, dizi[0]]).T
                u = np.asmatrix(eigv[:, dizi[0]]).T
                # the required variation at eigenvalue
                coef = min([-eigs[dizi[0]].real + 1e-7, 0.01])
                for y in range(2 * t):
                    """ This variable gives the coefficients next to the each
                        element of dS matrix at the right side of 5th equation
                        of the article
                    """
                    c[y] = (
                        ((v.T) * (-(smatrix.H) * temp[y] - (temp[y].H) * smatrix) * u)
                        / (v.T * u)
                    )[0, 0].real

                def constraint1(x, grad=0, coef=coef):
                    """This value should be positive for new value of
                    eigenvalue to be positive"""
                    return -coef + np.sum([x[i] * c[i] for i in range(2 * t)])

                def constraint1_der(x):
                    """constraint1 fonksiyonunun turevi"""
                    return c

                def func_for_minimize(x, grad=0):
                    """bu deger minimize edilmeli
                    yani S-matrixteki degisim gerekli minimum duzeyde olmali
                    """
                    return np.sum([y**2 for y in x])

                def func_for_minimize_der(x):
                    """func_for_minimize fonksiyonunun turevi"""
                    return 2 * x

                cons = ({"type": "ineq", "fun": constraint1, "jac": constraint1_der},)
                if "scipy.optimize" in sys.modules:
                    from scipy.optimize import minimize

                    res = minimize(
                        func_for_minimize,
                        xvar,
                        jac=func_for_minimize_der,
                        constraints=cons,
                        method="SLSQP",
                        options={"disp": False},
                    )
                    x = res.x
                else:
                    try:
                        import nlopt

                        opt = nlopt.opt(nlopt.GN_ESCH, len(2 * t))
                        opt.add_inequality_constraint(constraint1)
                        # opt.set_maxeval(1000)
                        # opt.set_maxtime(5)
                        x = opt.optimize(xvar)
                    except Exception as e:
                        print(repr(e))
                        print("Error at root finding with NLOPT")

                for y in range(t):
                    perturbation[(y / ps), y % ps] = x[2 * y] + x[2 * y + 1] * 1.0j
                smatrix = smatrix + perturbation
                # tempmatrix=np.matrix(np.eye(ps).astype(complex))-smatrix.H*smatrix
                # eigs,eigv=eig(tempmatrix)
                # print "eigs_after_iter ",eigs
            for y in range((ps) ** 2):
                sdata[index, y] = smatrix[(y / ps), y % ps]

    def write2file(
        self,
        filename: str = "",
        parameter: str = "S",
        freq_unit: str = "",
        data_format: str = "",
        normalized: Optional[float] = 50.0,
        write_imps: bool = True,
    ):
        """
        This function writes a parameter (S, Y or Z) file. If the filename given does not have the proper filename extension, it is corrected.

        Args:
            filename (str, optional): Filename to be written. Defaults to "".
            parameter (str, optional): Parameter to be written (S, Y or Z). Defaults to "S".
            freq_unit (str, optional): Frequency unit (GHz, MHz, kHz or Hz). Defaults to "Hz".
            data_format (str, optional): Format of file DB, RI or MA. Defaults to "".
            normalized ((float, None), optional): Normalization of output file. For S-parameters, this is the reference impedance. If None is given, unnormalized S-parameters are written. For other parameters, this is used as normalization constant. If None is given, 1 is used. Defaults to "50.0".
            write_imps(bool): For unnormalized S-parameters, write impedance data to file.
        """
        if filename == "":
            filename = self.file_name
        if freq_unit == "":
            freq_unit = self.file_freq_unit
        freq_unit = freq_unit.upper()
        if data_format == "":
            data_format = self.file_data_format
        parameter = parameter.upper()

        ext = "s" + str(self.n_ports) + "p"
        if not filename.endswith("." + ext):
            filename = filename + "." + ext

        f = open(filename, "w")
        if normalized:
            f.write(
                "# "
                + freq_unit
                + " "
                + parameter
                + " "
                + data_format
                + " R "
                + str(normalized)
                + "\n"
            )
            if parameter == "S":
                data = self.change_ref_impedance(normalized, inplace=0).sdata
        else:
            if parameter == "S":
                f.write("# " + freq_unit + " " + parameter + " " + data_format + "\n")
            else:
                f.write(
                    "# " + freq_unit + " " + parameter + " " + data_format + " R 1.0\n"
                )
        for i, portname in enumerate(self.port_names):
            f.write(f"! Port[{i + 1}] = {portname}\n")

        freqs = self.freqs

        if parameter != "S":
            coef = normalized if normalized else 1.0
            if parameter in ["Y", "Z"]:
                self.calc_syz()
                if parameter == "Y":
                    data = self.ydata / coef
                elif parameter == "Z":
                    data = self.zdata / coef
        else:
            if not normalized:
                data = self.sdata

        if not normalized:
            imp = self.prepare_ref_impedance_array(self.refimpedance)
            impT = imp.T

        ps = self.n_ports
        if ps == 2:
            data[:, 1], data[:, 2] = data[:, 2], data[:, 1].copy()

        temp = 1.0 / fcoef[freq_unit]
        max_params_per_line = 4
        if ps == 3:
            max_params_per_line = 3
        if data_format == "RI":
            for x in range(len(freqs)):
                print("\n%-12.9f" % (freqs[x] * temp) + "    ", end="", file=f)
                for j in range(ps**2):
                    print(
                        "%-12.12f    %-12.12f"
                        % (np.real(data[x, j]), np.imag(data[x, j])),
                        end="",
                        file=f,
                    )
                    if (j + 1) % max_params_per_line == 0 and j < (ps**2 - 1):
                        print("\n     ", end="", file=f)
                    elif j != ps**2 - 1:
                        print("  ", end="", file=f)
                if not normalized and write_imps:
                    print(
                        "! Port  "
                        + " ".join(
                            [
                                f"{np.real(impT[p][x])} {np.imag(impT[p][x])}"
                                for p in range(ps)
                            ]
                        ),
                        file=f,
                    )
        elif data_format == "MA":
            for x in range(len(freqs)):
                print("\n%-12.9f" % (freqs[x] * temp) + "    ", end="", file=f)
                for j in range(ps**2):
                    print(
                        "%-12.12f    %-12.12f"
                        % (np.abs(data[x, j]), np.angle(data[x, j], deg=1)),
                        end="",
                        file=f,
                    )
                    if (j + 1) % max_params_per_line == 0 and j < (ps**2 - 1):
                        print("\n     ", end="", file=f)
                    elif j != ps**2 - 1:
                        print("  ", end="", file=f)
                if not normalized and write_imps:
                    print(
                        "! Port  "
                        + " ".join(
                            [
                                f"{np.real(impT[p][x])} {np.imag(impT[p][x])}"
                                for p in range(ps)
                            ]
                        ),
                        file=f,
                    )
        else:
            for x in range(len(freqs)):
                print("\n%-12.9f" % (freqs[x] * temp) + "    ", end="", file=f)
                for j in range(ps**2):
                    print(
                        "%-12.12f    %-12.12f"
                        % (
                            20 * np.log10(np.abs(data[x, j])),
                            np.angle(data[x, j], deg=1),
                        ),
                        end="",
                        file=f,
                    )
                    if (j + 1) % max_params_per_line == 0 and j < (ps**2 - 1):
                        print("\n     ", end="", file=f)
                    elif j < (ps**2 - 1):
                        print("  ", end="", file=f)
                if not normalized and write_imps:
                    print(
                        "! Port  "
                        + " ".join(
                            [
                                f"{np.real(impT[p][x])} {np.imag(impT[p][x])}"
                                for p in range(ps)
                            ]
                        ),
                        file=f,
                    )
        print("", file=f)
        f.close()

    def connect_2_ports_list(
        self, conns: list[tuple[int, int]], inplace: int = -1
    ) -> "spfile":
        """
        Short circuit ports together one-to-one. Short circuited ports are removed.
        Ports that will be connected are given as tuples in list *conns*
        i.e. conns=[(p1,p2),(p3,p4),..]
        The order of remaining ports is kept.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            conns (list of tuples): A list of 2-tuples of integers showing the ports connected
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        conns = [[i, j] for i, j in conns]
        for i in range(len(conns)):
            k, m = conns[i]
            obj.connect_2_ports(k, m)
            for j in range(i + 1, len(conns)):
                conns[j][0] = conns[j][0] - (conns[j][0] > k) - (conns[j][0] > m)
                conns[j][1] = conns[j][1] - (conns[j][1] > k) - (conns[j][1] > m)
        return obj

    def connect_2_ports(self, k: int, m: int, inplace: int = -1) -> "spfile":
        """
        Port-m is connected to port-k and both ports are removed.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            k (int): First port index to be connected.
            m (int): Second port index to be connected.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        k, m = min(k, m), max(k, m)

        if not hasattr(obj.refimpedance, "__iter__"):
            objrefimp = [obj.refimpedance] * obj.n_ports
        else:
            objrefimp = obj.refimpedance

        newrefimpedance = (
            list(objrefimp[: k - 1]) + list(objrefimp[k : m - 1]) + list(objrefimp[m:])
        )
        port_names = (
            obj.port_names[: k - 1] + obj.port_names[k : m - 1] + obj.port_names[m:]
        )
        obj.change_ref_impedance(50.0)
        ns = len(obj.freqs)
        ps = obj.n_ports
        sdata = np.ones((ns, (ps - 2) ** 2), dtype=complex)
        S = obj.S
        for i in range(1, ps - 1):
            ii = i + (i >= k) + (i >= (m - 1))
            for j in range(1, ps - 1):
                jj = j + (j >= k) + (j >= (m - 1))
                index = (ps - 2) * (i - 1) + (j - 1)
                temp = (
                    S(k, jj) * S(ii, m) * (1 - S(m, k))
                    + S(m, jj) * S(ii, k) * (1 - S(k, m))
                    + S(k, jj) * S(m, m) * S(ii, k)
                    + S(m, jj) * S(k, k) * S(ii, m)
                )
                temp = S(ii, jj) + temp / (
                    (1 - S(m, k)) * (1 - S(k, m)) - S(k, k) * S(m, m)
                )
                sdata[:, index] = temp
        obj.n_ports = ps - 2
        obj.sdata = sdata
        obj.refimpedance = [50.0] * obj.n_ports
        obj.change_ref_impedance(newrefimpedance)
        obj.port_names = port_names
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def convert_2_ports_single_ended_to_mixed_mode(
        self,
        p1: int,
        p2: int,
        convention: int = 1,
        impedance: float = 50.0,
        inplace: int = -1,
    ) -> "spfile":
        """
        Remove p1 and p2 ports and add an even (common) mode of p1 and p2 and add an odd (differential) mode (p1+, p2-). The difference between definitions of common/differential and even/odd conventions is the reference impedance.

        Zdiff = 2*Zodd
        Zcommon = Zoe/2

        Args:
            p1 (int): First port.
            p2 (int): Second port.
            convention (int, optional): If 1 use differential/common mode, else use odd/even mode definitions.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New *spfile* object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        pnames = [
            obj.port_names[p1 - 1],
            obj.port_names[p2 - 1],
            f"Even_{obj.port_names[p1 - 1]}_{obj.port_names[p2 - 1]}",
            f"Odd_{obj.port_names[p1 - 1]}_{obj.port_names[p2 - 1]}",
        ]
        s2m = spfile.ideal_single2mixed(
            freqs=obj.freqs, portnames=pnames, impedance=impedance
        )
        if convention == 1:
            s2m.refimpedance = [impedance, impedance, impedance / 2, impedance * 2]
        obj.connect_network_multi_conn(s2m, [(p1, 1), (p2, 2)], inplace=1)
        return obj

    def connect_2_ports_retain(self, k: int, m: int, inplace: int = -1) -> "spfile":
        """
        Port-m is connected to port-k and both ports are removed. New port becomes the last port of the circuit.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            k (int): First port index to be connected.
            m (int): Second port index to be connected.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New *spfile* object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        ideal3port = spfile(freqs=obj.freqs, n_ports=3)
        ideal3port.set_smatrix_at_frequency_point(
            range(len(ideal3port.freqs)), network.idealNport(3)
        )
        ps = obj.n_ports
        k, m = min(k, m), max(k, m)
        obj.connect_network_1_conn(ideal3port, m, 1, False, inplace=1)
        obj.connect_2_ports(k, ps)
        return obj

    def connect_network_1_conn_retain(
        self, EX: "spfile", k: int, m: int, inplace: int = -1
    ) -> "spfile":
        """Port-m of EX circuit is connected to port-k of this circuit. This connection point will also be a port. Remaining ports of EX are added to the port list of this circuit in order. The port of connection point will be the last port of the final network.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            EX (spfile): External network to be connected to this.
            k (int): Port number of self to be connected.
            m (int): Port number of EX to be connected.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.
            preserveportnumbers1 (bool, optional): if True, the number of the first added port will be k. Defaults to False.

        Returns:
            spfile: Connected network
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        ideal3port = spfile(freqs=obj.freqs, n_ports=3)
        ideal3port.set_smatrix_at_frequency_point(
            list(range(len(ideal3port.freqs))), network.idealNport(3)
        )
        ideal3port.gammas = np.array(
            [EX.gammas[m - 1], EX.gammas[m - 1], EX.gammas[m - 1]]
        )
        ideal3port.refimpedance = [
            EX.refimpedance[m - 1],
            EX.refimpedance[m - 1],
            EX.refimpedance[m - 1],
        ]
        ex = EX.connect_network_1_conn(ideal3port, m, 1, False, inplace=0)
        psex = ex.get_no_of_ports()
        obj.connect_network_1_conn(ex, k, psex, False, inplace=1)
        return obj

    def connect_network_multi_conn(
        self, EX: "spfile", port_pairs: list[tuple[int, int]], inplace: int = -1
    ) -> "spfile":
        """
        Make multiple connections between this *spfile* object and *EX*. Connected ports are removed.
        Ports that will be connected are given as tuples in *port_pairs* list
        i.e. port_pairs=[(p1,p2),(p3,p4),..].
        The index of the remaining ports of this *spfile* objects are retained.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            EX (spfile): External network to be connected to this network.
            port_pairs (list of tuples): A list of 2-tuples of integers showing the ports connected.
                                         First element of each item is the port numebr of this
                                         network and the second element is of EX.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New spfile object
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        pn1 = obj.n_ports
        port_pairs = sorted(port_pairs, key=lambda x: x[1])
        obj.connect_network_1_conn(
            EX, port_pairs[0][0], port_pairs[0][1], preserveportnumbers=True, inplace=1
        )
        newportlist = [
            [i, j + pn1 - 2] if j > 2 else (i, port_pairs[0][0])
            for i, j in port_pairs[1:]
        ]
        obj.connect_2_ports_list(newportlist)
        return obj

    def connect_network_1_conn(
        self,
        EX: "spfile",
        k: int,
        m: int,
        preserveportnumbers: bool = False,
        preserveportnames: bool = False,
        inplace: int = -1,
    ) -> "spfile":
        """
        Port-m of EX circuit is connected to port-k of this circuit. Both of these ports will be removed. Remaining ports of EX are added to the port list of this circuit in order.
        Reference: QUCS technical.pdf, S-parameters in CAE programs, p.29

        Args:
            EX (spfile): External network to be connected to this.
            k (int): Port number of self to be connected.
            m (int): Port number of EX to be connected.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.
            preserveportnumbers (bool, optional): if True, the number of the first added port will be k. Defaults to False.

        Returns:
            spfile: Connected network
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        current_port_names = obj.port_names[:]

        if not hasattr(obj.refimpedance, "__iter__"):
            objrefimp = [obj.refimpedance] * obj.n_ports
        else:
            objrefimp = obj.refimpedance

        if not hasattr(EX.refimpedance, "__iter__"):
            exrefimp = [EX.refimpedance] * EX.n_ports
        else:
            exrefimp = EX.refimpedance

        newrefimpedance = (
            list(objrefimp[: k - 1])
            + list(objrefimp[k:])
            + list(exrefimp[: m - 1])
            + list(exrefimp[m:])
        )
        newgammas = (
            list(obj.gammas[: k - 1])
            + list(obj.gammas[k:])
            + list(EX.gammas[: m - 1])
            + list(EX.gammas[m:])
        )
        port_names = (
            obj.port_names[: k - 1]
            + obj.port_names[k:]
            + EX.port_names[: m - 1]
            + EX.port_names[m:]
        )
        EX.change_ref_impedance(50.0)
        obj.change_ref_impedance(50.0)
        EX.set_frequency_points(obj.freqs)
        ps1 = obj.n_ports
        ps2 = EX.n_ports
        ps = ps1 + ps2 - 2
        sdata = np.ones((len(obj.freqs), ps**2), dtype=complex)
        S = obj.S
        for i in range(1, ps1):
            ii = i + (i > (k - 1))
            for j in range(1, ps1):
                jj = j + (j > (k - 1))
                index = (i - 1) * ps + (j - 1)
                sdata[:, index] = S(ii, jj) + S(k, jj) * EX.S(m, m) * S(ii, k) / (
                    1.0 - S(k, k) * EX.S(m, m)
                )
        for i in range(1, ps2):
            ii = i + (i > (m - 1))
            for j in range(1, ps1):
                jj = j + (j > (k - 1))
                index = (i + ps1 - 1 - 1) * ps + (j - 1)
                sdata[:, index] = S(k, jj) * EX.S(ii, m) / (1.0 - S(k, k) * EX.S(m, m))
        for i in range(1, ps1):
            ii = i + (i > (k - 1))
            for j in range(1, ps2):
                jj = j + (j > (m - 1))
                index = (i - 1) * ps + (j + ps1 - 1 - 1)
                sdata[:, index] = EX.S(m, jj) * S(ii, k) / (1.0 - EX.S(m, m) * S(k, k))
        for i in range(1, ps2):
            ii = i + (i > (m - 1))
            for j in range(1, ps2):
                jj = j + (j > (m - 1))
                index = (i + ps1 - 1 - 1) * ps + (j + ps1 - 1 - 1)
                sdata[:, index] = EX.S(ii, jj) + EX.S(m, jj) * S(k, k) * EX.S(ii, m) / (
                    1.0 - EX.S(m, m) * S(k, k)
                )
        obj.n_ports = ps
        obj.sdata = sdata
        obj.refimpedance = [50.0] * obj.n_ports
        obj.change_ref_impedance(newrefimpedance)
        obj.gammas = np.array(newgammas)
        obj.port_names = port_names
        if preserveportnumbers:
            portorder = list(range(1, ps + 1))
            portorder.insert(k - 1, portorder.pop(ps1 - 1))
            obj.snp2smp(portorder)
            if preserveportnames:
                obj.port_names[: len(current_port_names)] = current_port_names
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None

        return obj

    def add_abs_noise(
        self, dbnoise: float = 0.1, phasenoise: float = 0.1, inplace: int = -1
    ) -> "spfile":
        """
        This method adds random amplitude and phase noise to the S-parameter data. Mean value for both noises are 0.

        Args:
            dbnoise (float, optional): Standard deviation of amplitude noise in dB. Defaults to 0.1.
            phasenoise (float, optional): Standard deviation of phase noise in degrees. Defaults to 0.1.
            inplace (int, optional): object editing mode. Defaults to -1.

        Returns:
            spfile: object with noisy data
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        n = obj.n_ports**2
        ynew = []
        sdata = np.zeros((len(obj.freqs), n), dtype=complex)
        for j in range(n):
            ydb = np.array(
                [20 * np.log10(abs(obj.sdata[k, j])) for k in range(len(obj.freqs))]
            )
            yphase = np.array(
                [np.angle(obj.sdata[k, j], deg=1) for k in range(len(obj.freqs))]
            )  #  degree
            ynew_db = ydb + dbnoise * np.random.normal(len(ydb))
            ynew_ph = yphase + phasenoise * np.random.normal(size=len(yphase))
            ynew_mag = 10 ** (ynew_db / 20.0)
            ynew = ynew_mag * (
                np.cos(ynew_ph * np.pi / 180) + 1.0j * np.sin(ynew_ph * np.pi / 180)
            )
            sdata[:, j] = ynew
        obj.sdata = sdata
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def smoothing(
        self,
        smoothing_length: int = 5,
        params: Optional[list[tuple[int, ...]]] = None,
        freq_limits=(None, None),
        inplace: int = -1,
    ) -> "spfile":
        """
        This method applies moving average smoothing to the S-parameter data

        Args:
            smoothing_length (int, optional): Number of points used for smoothing. Defaults to 5.
            params(list, optional): list of 2-tuples of parameters (like [(1,1),(2,2),(2,1)])
            inplace (int, optional): object editing mode. Defaults to -1.

        Returns:
            spfile: Network object with smooth data
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        n = obj.n_ports**2
        ynew = []

        f1, f2 = freq_limits

        if f1 is None:
            n1 = 0
        else:
            temp = [x > f1 * 0.99999 for x in obj.freqs]
            n1 = temp.index(True)

        if f2 is None:
            n2 = len(obj.freqs)
        else:
            temp = [x < f2 * 1.00001 for x in obj.freqs]
            n2 = temp.index(False)

        # sdata = np.zeros((len(obj.freqs), n), dtype=complex)
        sdata = obj.sdata

        if params is None:
            params = list(itertools.product(list(range(1, obj.n_ports + 1)), repeat=2))
        print(f"{params=}")

        for p1, p2 in params:
            j = obj.column_of_data(p1, p2)
            ydb = np.array(
                # [20 * np.log10(abs(obj.sdata[k, j])) for k in range(len(obj.freqs))]
                [20 * np.log10(abs(obj.sdata[k, j])) for k in range(n1, n2)]
            )
            yphase = (
                np.unwrap(
                    # [np.angle(obj.sdata[k, j], deg=0) for k in range(len(obj.freqs))]
                    [np.angle(obj.sdata[k, j], deg=0) for k in range(n1, n2)]
                )
                * 180.0
                / np.pi
            )  # degree
            ynew_db = smooth(ydb, window_len=smoothing_length, window="hanning")
            ynew_ph = smooth(yphase, window_len=smoothing_length, window="hanning")
            ynew_mag = 10 ** (ynew_db / 20.0)
            ynew = ynew_mag * (
                np.cos(ynew_ph * np.pi / 180) + 1.0j * np.sin(ynew_ph * np.pi / 180)
            )
            # sdata[:, j] = ynew
            sdata[n1:n2, j] = ynew
        obj.sdata = sdata
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def interpolate(
        self, number_of_points: int = 5, interptype: str = "spline", inplace: int = -1
    ) -> "spfile":
        """This method increases the number of frequencies through interpolation.

        Args:
            number_of_points (int, optional): Number of points used for interpolation. Defaults to 5.
            interptype(str, optional): Type of interpolation, linear or spline. Default is spline.
            inplace (int, optional): object editing mode. Defaults to -1.

        Returns:
            spfile: Network object with smooth data
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        n = obj.n_ports**2
        frequencies = self.freqs
        if number_of_points > 0:
            frekstep = frequencies[1] - frequencies[0]
            frequencies = (
                np.array(list(range((len(frequencies) - 1) * number_of_points + 1)))
                * frekstep
                / number_of_points
                + frequencies[0]
            )

        sdata = np.zeros((len(frequencies), n), dtype=complex)
        for j in range(n):
            data_orig = obj.sdata[:, j]
            data_new = obj.interpolate_data(
                data_orig, frequencies, interptype=interptype
            )
            sdata[:, j] = data_new
        obj.sdata = sdata
        obj.freqs = frequencies
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def data_array(
        self,
        data_format: str = "DB",
        M: str = "S",
        i: int = 1,
        j: int = 1,
        freqs: Optional[list | NDArray] = None,
        ref: "Optional[spfile]" = None,
        DCInt: float = 0,
        DCValue: float = 0.0,
        smoothing: int = 0,
        interp_coeff: int = 0,
        interptype: str = "spline",
        unwrap_period=2 * np.pi,
    ) -> NDArray:
        """
        Return a network parameter between ports *i* and *j* (:math:`M_{i j}`) at specified frequencies in specified format.

        Args:
            data_format (str, optional): Defaults to "DB". The format of the data returned. Possible values (case insensitive):
                -   "K": Stability factor of 2-port
                -   "MU1": Input stability factor of 2-port
                -   "MU2": Output stability factor of 2-port
                -   "VSWR": VSWR at port i
                -   "MAG": Magnitude of :math:`M_{i j}`
                -   "DB": Magnitude of :math:`M_{i j}` in dB
                -   "REAL": Real part of :math:`M_{i j}`
                -   "IMAG": Imaginary part of :math:`M_{i j}`
                -   "PHASE": Phase of :math:`M_{i j}` in degrees between 0-360
                -   "UPHASE": Unwrapped Phase of :math:`M_{i j}` in degrees
                -   "GDELAY": Group Delay of :math:`M_{i j}` in seconds
            M (str, optional): Defaults to "S". Possible values (case insensitive):
                -   "S": Return S-parameter data
                -   "Y": Return Y-parameter data
                -   "Z": Return Z-parameter data
                -   "ABCD": Return ABCD-parameter data
            i (int, optional): First port number. Defaults to 1.
            j (int, optional): Second port number. Defaults to 1. Ignored for *data_format* ="VSWR"
            freqs ((float, list, numpy.ndarray), optional): Defaults to []. List of frequencies in Hz. If an empty list is given, networks whole frequency range is used.
            ref (spfile, optional): Defaults to None. If given the data of this network is subtracted from the same data of *ref* object.
            DCInt (int, optional): Defaults to 0. If 1, DC point given by *DCValue* is used at frequency interpolation if *frequencies* is not [].
            DCValue (complex, optional): Defaults to 0.0. DCValue that can be used for interpolation over frequency.
            smoothing (int, optional): Defaults to 0. if this is higher than 0, it is used as the number of points for smoothing.
            interp_coeff (int, optional): Defaults to 0. If this is higher than 0, it is taken as the number of frequencies that will be added between 2 consecutive frequency points. By this way, number of frequencies is increased by interpolation.
            interptype(str, optional): Type of interpolation, linear or spline. Default is spline.

        Returns:
            numpy.array: Network data array
        """
        if i > self.n_ports or j > self.n_ports:
            print(
                "Error: port index is higher than number of ports!"
                + "\t"
                + str(i)
                + "\t"
                + str(j)
            )
            return []
        data_format = data_format.upper()
        M = M.upper()

        freq_input_float = False

        if freqs is None:
            frequencies = self.freqs
            nointerp = True
        else:
            try:
                frequencies = freqs[:]
                nointerp = False
            except (IndexError, TypeError):
                frequencies = np.array([freqs])
                freq_input_float = True
                nointerp = False

        if data_format == "K":
            return self.stability_factor_k(i, j, freqs=frequencies, smoothing=smoothing)
        if data_format == "MU1":
            return self.stability_factor_mu1(
                i, j, freqs=frequencies, smoothing=smoothing
            )
        if data_format == "MU2":
            return self.stability_factor_mu2(
                i, j, freqs=frequencies, smoothing=smoothing
            )
        if data_format == "VSWR" and i != j:
            j = i

        if interp_coeff > 0 and not nointerp:
            frekstep = frequencies[1] - frequencies[0]
            frequencies = (
                np.array(list(range((len(frequencies) - 1) * interp_coeff + 1)))
                * frekstep
                / interp_coeff
                + frequencies[0]
            )

        freqsin = self.freqs
        mag_threshold = sys.float_info.min

        if DCInt == 1:
            dcdb = [20 * np.log10((np.abs(DCValue) + mag_threshold))]
            dcph = [np.angle(DCValue, deg=False)]
            np.insert(freqsin, 0, 0.0)
        else:
            dcdb = []
            dcph = []

        n = (i - 1) * self.n_ports + (j - 1)
        if M == "S" or data_format == "GDELAY":
            if self.sdata is None:
                if self.ydata is not None:
                    self.calc_syz("Y")
                elif self.zdata is not None:
                    self.calc_syz("Z")
                else:
                    print("Invalid Matrices - Y")
            ydb = np.concatenate(
                [dcdb, 20 * np.log10(abs(self.sdata[:, n]) + mag_threshold)]
            )
            yph = np.unwrap(
                np.concatenate([dcph, np.angle(self.sdata[:, n], deg=0)]),
                period=unwrap_period,
            )

        elif M == "Y":
            if self.ydata is None:
                if self.sdata is not None:
                    self.calc_syz("S")
                elif self.zdata is not None:
                    self.calc_syz("Z")
                else:
                    print("Invalid Matrices - Y")
            ydb = np.concatenate(
                [dcdb, 20 * np.log10(abs(self.ydata[:, n]) + mag_threshold)]
            )
            yph = np.unwrap(
                np.concatenate([dcph, np.angle(self.ydata[:, n], deg=0)]),
                period=unwrap_period,
            )

        elif M == "T":
            if self.tdata is None:
                self.s2t()
            ydb = np.concatenate(
                [dcdb, 20 * np.log10(abs(self.tdata[:, n]) + mag_threshold)]
            )
            yph = np.unwrap(
                np.concatenate([dcph, np.angle(self.tdata[:, n], deg=0)]),
                period=unwrap_period,
            )

        elif M == "Z":
            if self.zdata is None:
                if self.sdata is not None:
                    self.calc_syz("S")
                elif self.ydata is not None:
                    self.calc_syz("Y")
                else:
                    print("Invalid Matrices - Y")
            ydb = np.concatenate(
                [dcdb, 20 * np.log10(abs(self.zdata[:, n]) + mag_threshold)]
            )
            yph = np.unwrap(
                np.concatenate([dcph, np.angle(self.zdata[:, n], deg=0)]),
                period=unwrap_period,
            )

        elif M == "ABCD":
            if self.abcddata is None:
                self.s2abcd()
            ydb = np.concatenate(
                [dcdb, 20 * np.log10(abs(self.abcddata[:, n]) + mag_threshold)]
            )
            yph = np.unwrap(
                np.concatenate([dcph, np.angle(self.abcddata[:, n], deg=0)]),
                period=unwrap_period,
            )

        yph = yph * 180.0 / np.pi

        if nointerp:
            ynew_db = ydb
            ynew_ph = yph

        elif len(self.freqs) > 1:
            ynew_db = self.interpolate_data(
                ydb, frequencies, freqsin=freqsin, interptype=interptype
            )
            ynew_ph = self.interpolate_data(
                yph, frequencies, freqsin=freqsin, interptype=interptype
            )
        else:
            ynew_db = np.full(len(frequencies), ydb)
            ynew_ph = np.full(len(frequencies), yph)

        if ref:
            ynew_db = ynew_db - ref.data_array(
                "DB", M, i, j, frequencies, interptype=interptype
            )
            ynew_ph = ynew_ph - ref.data_array(
                "UPHASE", M, i, j, frequencies, interptype=interptype
            )

        if smoothing > 0:
            smoothing = np.min([len(self.freqs) - 1, smoothing])
            ynew_db = smooth(ynew_db, window_len=smoothing, window="hanning")
            ynew_ph = smooth(ynew_ph, window_len=smoothing, window="hanning")

        if data_format == "COMPLEX":
            if nointerp and smoothing == 0:
                if M == "S":
                    ynew = self.sdata[:, n]
                elif M == "Z":
                    ynew = self.zdata[:, n]
                elif M == "Y":
                    ynew = self.ydata[:, n]
                elif M == "T":
                    ynew = self.tdata[:, n]
                elif M == "ABCD":
                    ynew = self.abcddata[:, n]
            else:
                ynew_mag = 10 ** (ynew_db / 20.0)
                ynew = ynew_mag * (
                    np.cos(ynew_ph * np.pi / 180.0)
                    + 1.0j * np.sin(ynew_ph * np.pi / 180.0)
                )
        elif data_format == "DB":
            ynew = ynew_db
        elif data_format == "MAG":
            ynew = 10 ** (ynew_db / 20.0)
        elif data_format == "VSWR":
            mag = 10 ** (ynew_db / 20.0)
            ynew = (1.0 + mag) / (1.0 - mag)
        elif data_format == "REAL":
            ynew = 10 ** (ynew_db / 20.0) * np.cos(ynew_ph * np.pi / 180.0)
        elif data_format == "IMAG":
            ynew = 10 ** (ynew_db / 20.0) * np.sin(ynew_ph * np.pi / 180.0)
        elif data_format == "PHASE":
            ynew = np.mod(ynew_ph, 360.0)
        elif data_format == "UPHASE":
            ynew = ynew_ph
        elif data_format == "GDELAY":
            t = len(frequencies)
            ynew = [1] * t
            for k in range(1, t - 1):
                ynew[k] = (
                    -(ynew_ph[k + 1] - ynew_ph[k - 1])
                    / (frequencies[k + 1] - frequencies[k - 1])
                    / 360.0
                )
            ynew[0] = (
                -(ynew_ph[1] - ynew_ph[0]) / (frequencies[1] - frequencies[0]) / 360.0
            )
            ynew[t - 1] = (
                -(ynew_ph[t - 1] - ynew_ph[t - 2])
                / (frequencies[t - 1] - frequencies[t - 2])
                / 360.0
            )
            ynew = np.array(ynew)
        else:
            print("Error with data_format input argument!")
            return

        if freq_input_float:
            ynew = ynew[0]

        return ynew

    def extraction(self, measspfile: str) -> "spfile":
        """Extract die S-parameters using measurement data and simulated S-parameters
        Port ordering in *measspfile* is assumed to be the same as this *spfile*.
        Remaining ports are ports of block to be extracted.
        See "Extracting multiport S-parameters of chip" in technical document.

        Args:
            measspfile (spfile): *SPFILE* object of measured S-parameters of first k ports

        Returns:
            spfile: *SPFILE* object of die's S-parameters
        """
        refimpedance = self.refimpedance  # save to restore later
        self.change_ref_impedance(50.0)
        measspfile.change_ref_impedance(50.0)
        measspfile.set_frequency_points(self.freqs)
        k = measspfile.get_no_of_ports()
        ps = self.n_ports
        block = spfile(freqs=self.freqs, n_ports=ps - k)
        for i in range(len(self.freqs)):
            ST = np.matrix(self.sdata[i, :]).reshape(ps, ps)
            S11 = ST[:k, :k]
            S12 = ST[:k, k:]
            S21 = ST[k:, :k]
            S22 = ST[k:, k:]
            SM = np.matrix(measspfile.sdata[i, :]).reshape(k, k)
            SC = (S21 * (SM - S11).I * S12 + S22).I
            block.set_smatrix_at_frequency_point(i, SC)
        self.change_ref_impedance(refimpedance)
        return block

    def uniform_deembed(
        self,
        quantity: float | list,
        ports: str = "all",
        kind: str = "degrees",
        inplace: int = -1,
    ) -> "spfile":
        """This function deembeds some of the ports of S-parameters. Deembedding quantity can be:
            - Phase in degrees
            - Phase in radians
            - Length in meters
            - Delay in seconds

        A positive quantity means deembedding into the circuit.
        The Zc of de-embedding lines is the reference impedances of each port.

        Args:
            quantity (float or list): Quantity to be deembedded.
                - If a number is given, it is used for all frequencies and ports
                - If a list is given, if its size is 1, its element is used for all ports. If its size is equal to number of ports, the list is used for all frequencies.
                If size>1, then size should be equal to the number of frequencies. If an element of list is number, it is used for all ports. If an element of the list is also a list, the elements size should be same as the number of ports.
            ports (list, optional): List of port numbers to be deembedded. If not given all ports are deembedded.
            kind (string, optional): One of the following values, "degrees", "radians", "length" and "delay". Defaults to "degrees".
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: De-embedded spfile
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        ps = obj.n_ports
        kind = kind.lower()
        if ports == "all":
            portsmask = [1] * ps
        else:
            portsmask = [1 if i + 1 in ports else 0 for i in range(ps)]
        w = 2 * np.pi * obj.freqs
        N = len(obj.freqs)

        if isinstance(
            quantity, (complex, float, int)
        ):  # deembedding is the same for all freqs and ports
            quantity = N * [quantity]
        elif isinstance(quantity, (list, np.ndarray)):
            quantity = list(quantity)
            if len(quantity) == ps:
                quantity = N * [quantity]
            elif len(quantity) == 1:
                quantity = N * [quantity[0]]
            else:
                if not len(quantity) == N:
                    print("Wrong size of quantity parameter")
                    return
        for i in range(N):
            if isinstance(quantity[i], (complex, float, int)):
                quantity[i] = ps * [quantity[i]]
            smatrix = np.matrix(obj.sdata[i, :]).reshape(ps, ps)
            if "delay" in kind:
                PhaseMatrix = np.matrix(
                    np.diag(
                        [
                            np.exp(1j * w[i] * x * z)
                            for x, z in zip(quantity[i], portsmask)
                        ]
                    )
                )
            elif "rad" in kind:
                PhaseMatrix = np.matrix(
                    np.diag(
                        [np.exp(1j * x * z) for x, z in zip(quantity[i], portsmask)]
                    )
                )
            elif "deg" in kind:
                PhaseMatrix = np.matrix(
                    np.diag(
                        [
                            np.exp(1j * x * np.pi / 180.0 * z)
                            for x, z in zip(quantity[i], portsmask)
                        ]
                    )
                )
            elif "len" in kind:
                PhaseMatrix = np.matrix(
                    np.diag(
                        [
                            np.exp(x * y * z)
                            for x, y, z in zip(
                                quantity[i], self.gammas[:, i], portsmask
                            )
                        ]
                    )
                )
            Sm = PhaseMatrix * smatrix * PhaseMatrix
            obj.sdata[i, :] = Sm.reshape(ps**2)
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def S(
        self, i: int = 1, j: int = 1, data_format: str = "COMPLEX", **kwargs
    ) -> NDArray:
        """
        Gives :math:`S_{i j}` in *data_format* format.
        Uses *data_array* method internally. This is a convenience function for practical use.

        Args:
            i (int, optional): Port-1. Defaults to 1.
            j (int, optional): Port-2. Defaults to 1.
            data_format (str, optional): See *data_format* parameter of *data_array* method. Defaults to "COMPLEX".
            freqs(numpy.ndarray or list, optional): Frequency points of S-parameter data. Defaults to None which means data will be calculated for current frequency points of the network.

        Returns:
            numpy.array: :math:`S_{i j}` in *data_format* format
        """
        return self.data_array(data_format, "S", i, j, **kwargs)

    def ABCD(
        self, i: int = 1, j: int = 1, data_format: str = "COMPLEX", **kwargs
    ) -> NDArray:
        """
        Gives :math:`ABCD_{i j}` in *data_format* format.
        Uses *data_array* method internally. This is a convenience function for practical use.

        Args:
            i (int, optional): Port-1. Defaults to 1.
            j (int, optional): Port-2. Defaults to 1.
            data_format (str, optional): See *data_format* parameter of *data_array* method. Defaults to "COMPLEX".
            freqs(numpy.ndarray or list, optional): Frequency points of S-parameter data. Defaults to None which means data will be calculated for current frequency points of the network.

        Returns:
            numpy.array: :math:`S_{i j}` in *data_format* format
        """
        return self.data_array(data_format, "ABCD", i, j, **kwargs)

    def T(
        self, i: int = 1, j: int = 1, data_format: str = "COMPLEX", **kwargs
    ) -> NDArray:
        """
        Return :math:`T_{i j}` in format *data_format*
        Uses *data_array* method internally. A convenience function for practical use.

        Args:
            i (int, optional): Port-1. Defaults to 1.
            j (int, optional): Port-2. Defaults to 1.
            data_format (str, optional): See *data_format* parameter of *data_array* method. Defaults to "COMPLEX".

        Returns:
            numpy.array: :math:`T_{i j}` as *data_format*
        """
        return self.data_array(data_format, "T", i, j, **kwargs)

    def Z(
        self, i: int = 1, j: int = 1, data_format: str = "COMPLEX", **kwargs
    ) -> NDArray:
        """
        Return :math:`Z_{i j}` in format *data_format*
        Uses *data_array* method internally. A convenience function for practical use.

        Args:
            i (int, optional): Port-1. Defaults to 1.
            j (int, optional): Port-2. Defaults to 1.
            data_format (str, optional): See *data_format* parameter of *data_array* method. Defaults to "COMPLEX".

        Returns:
            numpy.array: :math:`Z_{i j}` as *data_format*
        """
        return self.data_array(data_format, "Z", i, j, **kwargs)

    def Y(
        self, i: int = 1, j: int = 1, data_format: str = "COMPLEX", **kwargs
    ) -> NDArray:
        """
        Return :math:`Y_{i j}` in format *data_format*
        Uses *data_array* method internally. A convenience function for practical use.

        Args:
            i (int, optional): Port-1. Defaults to 1.
            j (int, optional): Port-2. Defaults to 1.
            data_format (str, optional): See *data_format* parameter of *data_array* method. Defaults to "COMPLEX".

        Returns:
            numpy.array: :math:`Y_{i j}` as *data_format*
        """
        return self.data_array(data_format, "Y", i, j, **kwargs)

    def crop_with_frequency(
        self,
        fstart: Optional[float] = None,
        fstop: Optional[float] = None,
        inplace: int = -1,
    ) -> "spfile":
        """
        Crop the points below fstart and above fstop. No recalculation or interpolation occurs.

        Args:
            fstart (float, optional): Lower frequency for cropping. Default value is None which means no cropping will occur at lower frequency side.
            fstop (float, optional): Higher frequency for cropping. Default value is None which means no cropping will occur at higher frequency side.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: spfile object with new frequency points.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        if not fstart:
            index_begin = 0
        else:
            temp = [x > fstart * 0.99999 for x in obj.freqs]
            try:
                index_begin = temp.index(True)
            except ValueError:
                index_begin = 0

        if not fstop:
            index_end = None
        else:
            temp = [x < fstop * 1.00001 for x in obj.freqs]
            try:
                index_end = temp.index(False)
            except ValueError:
                index_end = None

        # temp = [x and x < fstop * 1.00001 for x in obj.freqs]
        # index_begin = temp.index(True)
        # try:
        #     index_end = temp.index(False, index_begin)
        # except ValueError:
        #     index_end = None
        obj.freqs = obj.freqs[index_begin:index_end]
        if isinstance(obj.refimpedance, (list, np.ndarray)):
            for i in range(obj.n_ports):
                if isinstance(obj.refimpedance[i], (list, np.ndarray)):
                    obj.refimpedance[i] = obj.refimpedance[i][index_begin:index_end]
        if len(obj.gammas) > 0:
            obj.gammas = obj.gammas[:, index_begin:index_end]
        obj.sdata = obj.sdata[index_begin:index_end, :]
        return obj

    def set_frequency_points(
        self, frequencies: list | NDArray, interptype: str = "spline", inplace: int = -1
    ) -> "spfile":
        """
        Set new frequency points. if S-parameter data generator function is available, use that to calculate new S-parameter data. If not, use interpolation/extrapolation. For new frequency points, S-parameters and reference impedances which are in the form of array are re-calculated.

        Args:
            frequencies ((list, numpy.ndarray)): New frequency array in Hz.
            interptype(str, optional): Type of interpolation, linear or spline. Default is spline.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: spfile object with new frequency points.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self
        if isinstance(frequencies, list):
            frequencies = np.array(frequencies)

        if isinstance(obj.refimpedance, (list, np.ndarray)):
            for i in range(obj.n_ports):
                if isinstance(obj.refimpedance[i], (list, np.ndarray)):
                    obj.refimpedance[i] = obj.interpolate_data(
                        obj.refimpedance[i], frequencies, interptype=interptype
                    )

        try:
            if len(obj.gammas) > 0:
                gammas = []
                for i in range(obj.n_ports):
                    gammas.append(
                        obj.interpolate_data(
                            obj.gammas[i], frequencies, interptype=interptype
                        )
                    )
                obj.gammas = np.array(gammas)
        except Exception as e:
            print(
                f"Error at setting gammas in set_frequency_points function: {repr(e)}"
            )

        if obj.sparam_gen_func is not None:
            obj.freqs = frequencies
            ns = len(obj.freqs)
            obj.sdata = np.zeros((ns, obj.n_ports**2), dtype=complex)
            for i in range(len(obj.freqs)):
                obj.set_smatrix_at_frequency_point(i, obj.sparam_gen_func(obj.freqs[i]))
        else:
            if len(obj.freqs) == 0:
                obj.freqs = frequencies
                ns = len(obj.freqs)
                obj.sdata = np.zeros((ns, obj.n_ports**2), dtype=complex)
            else:
                sdata = np.zeros((len(frequencies), obj.n_ports**2), dtype=complex)
                for i in range(1, obj.n_ports + 1):
                    for j in range(1, obj.n_ports + 1):
                        n = (i - 1) * obj.n_ports + (j - 1)
                        sdata[:, n] = obj.data_array(
                            "COMPLEX", "S", i, j, frequencies, interptype=interptype
                        )
                obj.freqs = frequencies
                obj.sdata = sdata
        obj.zdata = None
        obj.ydata = None
        obj.tdata = None
        obj.abcddata = None
        return obj

    def set_frequency_points_array(
        self, fstart: float, fstop: float, number_of_points: int, inplace: int = -1
    ) -> "spfile":
        """Set the frequencies of the object using start-end frequencies and number of points.

        Args:
            fstart (float): Start frequency.
            fstop (float): End frequency.
            NumberOfPoints (int): Number of frequencies.
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: spfile object with new frequency points.
        """
        return self.set_frequency_points(
            frequencies=np.linspace(fstart, fstop, number_of_points, endpoint=True),
            inplace=inplace,
        )

    def loss_to_s2p(self, inplace: int = -1) -> "spfile":
        """
        Convert 1-port ``SPFILE`` object to 2-port ``SPFILE`` object by assuming the 1-port S-parameter data is obtained by thru calibration and assuming perfect matching at both ports.

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New 2-port ``SPFILE`` object.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        obj.n_ports = 2
        temp = (obj.n_ports) ** 2
        ns = len(obj.freqs)
        newdata = np.zeros([ns, temp]).astype(complex)
        newdata[:, 0] = 1e-6 + 0j
        newdata[:, 1] = obj.sdata[:, 0]
        newdata[:, 2] = obj.sdata[:, 0]
        newdata[:, 3] = 1e-6 + 0j
        obj.sdata = newdata

        return obj

    def ref_to_s2p(self, inplace: int = -1):
        """
        Convert 1-port ``SPFILE`` object to 2-port ``SPFILE`` object by assuming the 1-port S-parameter data is
        input impedance from both ports and insertion loss is 120dB.

        Args:
            inplace (int, optional): Object editing mode. 0 to return a new object, 1 to modify the current object. Defaults to -1.

        Returns:
            spfile: New 2-port ``SPFILE`` object.
        """
        if inplace == -1:
            inplace = self.inplace
        if inplace == 0:
            obj = deepcopy(self)
            obj.inplace = 1
        else:
            obj = self

        obj.n_ports = 2
        temp = (obj.n_ports) ** 2
        ns = len(obj.freqs)
        newdata = np.zeros([ns, temp]).astype(complex)
        newdata[:, 1] = 1e-9 + 0j
        newdata[:, 0] = obj.sdata[:, 0]
        newdata[:, 3] = obj.sdata[:, 0]
        newdata[:, 2] = 1e-9 + 0j
        obj.sdata = newdata

        if not hasattr(obj.refimpedance, "__iter__"):
            obj.refimpedance = [obj.refimpedance, obj.refimpedance]
        else:
            obj.refimpedance = [obj.refimpedance[0], obj.refimpedance[0]]

        if not hasattr(obj.gammas, "__iter__"):
            obj.gammas = [obj.gammas, obj.gammas]
        elif len(obj.gammas) > 0:
            obj.gammas = [obj.gammas[0], obj.gammas[0]]

        return obj

    # Factory Methods to practically create specialized objects

    @classmethod
    def microstrip_step(cls, w1, w2, eps_r, h, t, freqs=None):
        """Create an ``spfile`` object corresponding to a microstrip step.

        Args:
            w1 (float): Width of microstrip line at port-1.
            w2 (float): Width of microstrip line at port-2.
            t (float): Thickness of metal.
            freqs (float, optional): Frequency list of object. Defaults to None. If None, frequencies should be set later.

        Returns:
            spfile: An spfile object equivalent to microstrip step.
        """
        obj = cls(n_ports=2, freqs=freqs)
        obj.set_sparam_gen_func(
            lambda x: network.abcd2s(
                tlines.microstrip_step_in_width(w1, w2, eps_r, h, t, x)
            )
        )
        return obj

    @classmethod
    def stripline_step(cls, w1, w2, eps_r, h1, h2, t, freqs=None):
        """Create an ``spfile`` object corresponding to a stripline step

        Args:
            w1 (float): Width of stripline line at port-1.
            w2 (float): Width of stripline line at port-2.
            eps_r (float): Relative permittivity of stripline substrate.
            h (float): Thickness of stripline substrate.
            t (float): Thickness of metal.
            freqs (float, optional): Frequency list of object. Defaults to None. If None, frequencies should be set later.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)
        obj.set_sparam_gen_func(
            lambda x: network.abcd2s(
                tlines.stripline_step_in_width(w1, w2, eps_r, h1, h2, t, x)
            )
        )
        return obj

    @classmethod
    def shunt_impedance(cls, Z, freqs=None):
        """Create an ``spfile`` object corresponding to a 2-port with only one shunt impedance

        Args:
            Z (float): Shunt impedance. If scalar, the same value is used for all frequencies, if an array or list is given, its length should be equal to the :freqs: length.
            freqs (list or numpy.ndarray): Frequency points of new :SPFILE: object.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)
        # obj.set_sparam_gen_func(lambda x: network.abcd2s(network.shunt_z(Z)))
        if np.isscalar(Z):  # use scalar Z for all freqs
            Z = np.ones(len(freqs)) * Z
        for i, zimp in enumerate(Z):
            obj.set_smatrix_at_frequency_point(
                i, network.abcd2s(network.shunt_z(zimp), Zo=50.0)
            )
        return obj

    @classmethod
    def series_impedance(cls, Z, freqs=None, Zref=50.0):
        """Create an ``spfile`` object corresponding to a 2-port with only one series impedance

        Args:
            Z (float): Series impedance. If scalar, the same value is used for all frequencies, if an array or list is given, its length should be equal to the :freqs: length.
            freqs (list or numpy.ndarray): Frequency points of new :SPFILE: object.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)
        # obj.set_sparam_gen_func(lambda x: network.abcd2s(network.series_z(Z)))
        if np.isscalar(Z):  # use scalar Z for all freqs
            Z = np.ones(len(freqs)) * Z
        if np.isscalar(Zref):  # use scalar Z for all freqs
            Zref = np.ones(len(freqs)) * Zref
        for i, zimp in enumerate(Z):
            obj.set_smatrix_at_frequency_point(
                i, network.abcd2s(network.series_z(zimp), Zo=Zref[i])
            )
        obj.gammas = [[None] * len(obj.freqs), [None] * len(obj.freqs)]
        return obj

    @classmethod
    def ideal_freq_independent_network(
        cls,
        smatrix,
        freqs=None,
        portnames: Optional[list[str]] = None,
        impedance: int | float | complex = 50.0,
    ):
        """Create an ``spfile`` object which has the same S-parameters for all frequencies.

        Args:
            Smatrix (numpy.matrix): S-Matrix.
            freqs (list or numpy.ndarray): Frequency points of new :SPFILE: object.

        Returns:
            spfile: An spfile object.
        """
        c = np.shape(smatrix)[0]
        obj = cls(n_ports=c, freqs=freqs)
        if portnames is not None:
            obj.port_names = portnames[:]
        for i in range(len(obj.freqs)):
            obj.set_smatrix_at_frequency_point(i, smatrix)
        obj.refimpedance = obj.n_ports * [impedance]
        return obj

    @classmethod
    def ideal_attenuator(cls, attenuation, freqs=None):
        """Create an ``spfile`` object of an ideal attenuator.

        Args:
            attenuation (float): S21 of the attenuator in dB.
            freqs (list or numpy.ndarray): Frequency points of new :SPFILE: object.

        Returns:
            spfile: An spfile object.
        """

        return cls.ideal_freq_independent_network(
            network.ideal_att(attenuation, db=True), freqs=freqs
        )

    @classmethod
    def ideal_single2mixed(cls, freqs=None, portnames=None, impedance: int | float | complex = 50.0):
        """Create an ``spfile`` object of an ideal single-ended to differential converter. Check docstring of mwtoolbox.network.single2mixed.

        Args:

            freqs (list or numpy.ndarray, optional): Frequency points of new :SPFILE: object.
            portnames (list of strings, optional): Port names.
            impedance(int, float or complex, optional): Reference impedance applied to all ports.

        Returns:
            spfile: An spfile object.
        """
        if portnames is None:
            portnames = ["IN1", "IN2", "EVEN", "ODD"]
        return cls.ideal_freq_independent_network(
            network.single2mixed(),
            freqs=freqs,
            portnames=portnames,
            impedance=impedance,
        )

    @classmethod
    def microstrip_line(cls, length, w, h, t, er, freqs=None):
        """Create an ``spfile`` object corresponding to a microstrip line.

        Args:
            length (float): Length of microstrip line.
            w (float): Width of microstrip line.
            h (float): Thickness of substrate.
            t (float): Thickness of metal.
            er (float): Relative permittivity of microstrip substrate.
            freqs (float, optional): Frequency list of object. Defaults to None. If None, frequencies should be set later.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)

        def spr(freq):
            Z, eeff = tlines.z_eeff_disp_thick_microstrip(w, h, t, er, freq)
            theta = 2 * np.pi * freq * np.sqrt(eeff) / c0 * length
            return network.abcd2s(network.tline(Z, theta))

        obj.set_sparam_gen_func(spr)
        return obj

    @classmethod
    def stripline(cls, length, w, er, h1, h2, t, freqs=None):
        """Create an ``spfile`` object corresponding to a stripline transmission line.

        Args:
            length (float): Length of cpwg line.
            w (float): Width of stripline.
            er (float): Relative permittivity of substrate.
            h1 (float): Thickness of substrate from bottom ground to bottom of line.
            h2 (float): Thickness of substrate from top line to top ground.
            t (float): Thickness of metal.
            freqs (float, optional): Frequency list of object. Defaults to None. If None, frequencies should be set later.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)

        def spr(freq):
            Z = tlines.z_thick_offset_stripline(w, er, h1, h2, t)
            theta = 2 * np.pi * freq * np.sqrt(er) / c0 * length
            return network.abcd2s(network.tline(Z, theta))

        obj.set_sparam_gen_func(spr)
        return obj

    @classmethod
    def cpwg_line(cls, length, w, th, er, s, h, freqs=None):
        """Create an ``spfile`` object corresponding to a cpwg transmission line.

        Args:
            length (float): Length of cpwg line.
            w (float): Width of cpwg line.
            th (float): Thickness of metal.
            er (float): Relative permittivity of substrate.
            s (float): Gap of cpwg line.
            h (float): Thickness of substrate.
            freqs (float, optional): Frequency list of object. Defaults to None. If None, frequencies should be set later.

        Returns:
            spfile: An spfile object.
        """
        obj = cls(n_ports=2, freqs=freqs)

        def spr(freq):
            Z, eeff = tlines.z_eeff_grounded_cpw_thick(w, th, er, s, h)
            theta = 2 * np.pi * freq * np.sqrt(eeff) / c0 * length
            return network.abcd2s(network.tline(Z, theta))

        obj.set_sparam_gen_func(spr)
        return obj


if __name__ == "__main__":
    sptline = spfile(freqs=[10e9], n_ports=2)
    theta = 90
    print(theta)
    sptline.set_smatrix_at_frequency_point(
        0, network.abcd2s(network.tline(50.0, 60 * np.pi / 180.0), 50.0)
    )
    print(sptline.sdata)
    sptline.uniform_deembed(-90 * np.pi / 180.0)
    print(sptline.sdata)
