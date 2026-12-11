"""Register the UMI v1.1 CAD grasp reference on the Maver wrist."""
from functools import lru_cache
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from .hardware import _point

APP = Path(__file__).resolve().parents[1]
ASSETS = APP / "models/umi_v1_1/mujoco"
DEPLOYMENT = APP.parents[1]


def _mj_rotation(element):
    import numpy as np
    from scipy.spatial.transform import Rotation

    quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    return Rotation.from_quat(quat[[1, 2, 3, 0]])


def _xyz(element, key="pos"):
    import numpy as np

    return np.fromstring(element.get(key, "0 0 0"), sep=" ")


@lru_cache(maxsize=2)
def _pad_references(side):
    """Area centroids of the inward-facing pad surfaces in the closed CAD pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    model = _model(side)
    plate = model.find(".//body[@name='b_plate']")
    plate_rotation = _mj_rotation(plate)
    pads = []
    for body_name, geom_name, close_deg, opening_sign in (
        ("l_base", "l_pad", -45.60, 1), ("r_base", "r_pad", 45.60, -1)
    ):
        body = plate.find(f"body[@name='{body_name}']")
        geom = body.find(f"geom[@name='{geom_name}']")
        mesh = model.find(f"./asset/mesh[@name='{geom.get('mesh')}']")
        joint = body.find("joint")
        rotation = plate_rotation * _mj_rotation(body)
        axis = rotation.apply(_xyz(joint, "axis"))
        pivot = _xyz(plate) + plate_rotation.apply(_xyz(body))
        # The supplied binary STLs are already in each finger's local frame.
        with (ASSETS / mesh.attrib["file"]).open("rb") as stream:
            stream.seek(80)
            count = int.from_bytes(stream.read(4), "little")
            triangles = np.fromfile(stream, dtype=[("normal", "<f4", 3), ("verts", "<f4", (3, 3)),
                                                    ("attribute", "<u2")], count=count)["verts"]
        closed = Rotation.from_rotvec(axis * np.deg2rad(close_deg)) * rotation
        faces = closed.apply(triangles.reshape(-1, 3)).reshape(-1, 3, 3) + pivot
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        areas = np.linalg.norm(normals, axis=1)
        # At closure the two broad contact faces point toward the center plane.
        inward = -np.sign(pivot[0]) * normals[:, 0] > .999 * areas
        if not inward.any():
            raise ValueError(f"No facing pad surface in the {side} UMI {geom_name} mesh")
        center = np.average(faces[inward].mean(axis=1), weights=areas[inward], axis=0)
        pads.append((pivot, axis * opening_sign, center))
    return pads


@lru_cache(maxsize=2)
def _model(side):
    if side not in ("left", "right"):
        raise ValueError("Select the left or right UMI gripper")
    filename = "umi_gripper_right.xml" if side == "right" else "umi_gripper.xml"
    return ET.parse(ASSETS / filename)


@lru_cache(maxsize=2)
def _tool_registration(side):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from hexfellow_deploy.robot.assembly import load_assembly

    # Supplier README section 4 gives root in link_7, with the GP80 plate removed.
    root_in_link7 = np.array([-.052, 0., .071])
    link7_from_root = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    robot = ET.parse(DEPLOYMENT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf")
    names = (("maver_x4_asm_mount2_frame", "attach_robot2_root") if side == "right" else
             ("maver_x4_asm_mount1_frame", "attach_robot_root"))
    link7_from_tool = Rotation.identity()
    tool_in_link7 = np.zeros(3)
    for name in names:
        origin = robot.find(f"./joint[@name='{name}'][@type='fixed']/origin")
        if origin is None:
            raise ValueError(f"Missing fixed wrist joint {name}")
        tool_in_link7 += link7_from_tool.apply(_xyz(origin, "xyz"))
        link7_from_tool *= Rotation.from_euler("xyz", _xyz(origin, "rpy"))
    assembly = load_assembly(DEPLOYMENT / "configs/robot/maver_gp80.yaml")
    nominal = np.asarray(assembly["gripper"]["tcp_in_tool_m"])
    tool_from_link7 = link7_from_tool.inv().as_matrix()
    return tool_from_link7 @ link7_from_root, tool_from_link7 @ (root_in_link7 - tool_in_link7) - nominal


def cad_offset(side, opening_deg=None):
    """Offset from the assembly TCP in tool axes, at zero shear.

    With an opening, target the midpoint of the original facing pad surfaces
    at the expected bottle-contact opening. This is a geometric reference.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    if opening_deg is None:
        point = _xyz(_model(side).find(".//body[@name='root']/site[@name='tcp_fixed']"))
    else:
        if type(opening_deg) not in (float, int) or not isfinite(opening_deg) or not 0 <= opening_deg <= 45:
            raise ValueError("UMI tool_opening_deg must be a CAD opening from 0 to 45 degrees")
        centers = [pivot + Rotation.from_rotvec(axis * np.deg2rad(opening_deg)).apply(center - pivot)
                   for pivot, axis, center in _pad_references(side)]
        point = np.mean(centers, axis=0)
    rotation, offset = _tool_registration(side)
    return tuple(float(x) for x in rotation @ point + offset)


def resolve_arm_tool(arm, *, preview=False):
    """A measured offset overrides CAD. Physical sites explicitly select their tool."""
    if arm.get("tcp_offset_m") is not None:
        return _point(arm["tcp_offset_m"]), "specified pinch offset"
    model = arm.get("tool_model")
    if model is None and not preview:
        if arm.get("tool_opening_deg") is not None:
            raise ValueError("Select arm.tool_model for the configured CAD opening")
        return None, "unspecified pinch point"
    if model not in (None, "umi_v1.1"):
        raise ValueError(f"Unknown pickup tool model {model!r}")
    side = arm.get("side", "right")
    opening = arm.get("tool_opening_deg")
    offset = cad_offset(side, opening)
    label = "nominal TCP" if opening is None else f"pad-face midpoint at {opening:g}° opening"
    return offset, f"UMI v1.1 {side} CAD · {label}, zero shear"
