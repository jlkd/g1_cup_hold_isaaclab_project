#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build local URDF assets for the fixed-base G1 cup-holding task."""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_G1_SOURCE = (
    Path.home() / "unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.urdf"
)


def _indent(tree: ET.ElementTree) -> None:
    """Indent an XML tree using the standard-library implementation."""
    ET.indent(tree, space="  ")


def build_g1(source: Path, destination: Path) -> None:
    """Create a valid 29-DOF G1 URDF with collidable rubber hands.

    Args:
        source: Source Unitree dual-arm URDF.
        destination: Generated URDF path.
    """
    source = source.resolve()
    tree = ET.parse(source)
    root = tree.getroot()

    # This also makes the builder compatible with Unitree's optional dual-arm
    # reduction, which retains a pelvis sensor after removing its parent link.
    for tag, name in (("joint", "imu_in_pelvis_joint"), ("link", "imu_in_pelvis")):
        node = root.find(f"{tag}[@name='{name}']")
        if node is not None:
            root.remove(node)

    mesh_root = source.parent
    for side in ("left", "right"):
        link = root.find(f"link[@name='{side}_rubber_hand']")
        if link is None:
            raise RuntimeError(f"Missing {side}_rubber_hand in {source}")
        if link.find("collision") is not None:
            continue
        collision = ET.SubElement(link, "collision", {"name": f"{side}_hand_collision"})
        ET.SubElement(collision, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(
            geometry,
            "mesh",
            {"filename": f"meshes/{side}_rubber_hand.STL"},
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    bundled_meshes = destination.parent / "meshes"
    bundled_meshes.mkdir(parents=True, exist_ok=True)
    copied_meshes: dict[str, Path] = {}
    for mesh in root.findall(".//mesh"):
        filename = Path(mesh.attrib["filename"])
        source_mesh = filename if filename.is_absolute() else mesh_root / filename
        source_mesh = source_mesh.resolve()
        if not source_mesh.is_file():
            raise FileNotFoundError(f"Missing G1 mesh: {source_mesh}")
        previous = copied_meshes.get(source_mesh.name)
        if previous is not None and previous != source_mesh:
            raise RuntimeError(
                f"Two source meshes share the basename {source_mesh.name}: "
                f"{previous} and {source_mesh}"
            )
        copied_meshes[source_mesh.name] = source_mesh
        shutil.copy2(source_mesh, bundled_meshes / source_mesh.name)
        mesh.attrib["filename"] = f"meshes/{source_mesh.name}"

    _indent(tree)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def _add_cylinder(
    link: ET.Element,
    *,
    name: str,
    radius: float,
    height: float,
    z: float,
    color: str,
) -> None:
    """Add matching visual and collision cylinders [m] to a URDF link."""
    visual = ET.SubElement(link, "visual", {"name": f"{name}_visual"})
    ET.SubElement(visual, "origin", {"xyz": f"0 0 {z:.7f}", "rpy": "0 0 0"})
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "cylinder", {"radius": str(radius), "length": str(height)})
    material = ET.SubElement(visual, "material", {"name": f"{name}_material"})
    ET.SubElement(material, "color", {"rgba": color})

    collision = ET.SubElement(link, "collision", {"name": f"{name}_collision"})
    ET.SubElement(collision, "origin", {"xyz": f"0 0 {z:.7f}", "rpy": "0 0 0"})
    geometry = ET.SubElement(collision, "geometry")
    ET.SubElement(geometry, "cylinder", {"radius": str(radius), "length": str(height)})


def build_cup(destination: Path, mass: float) -> None:
    """Create the measured three-section cup as one compound rigid body.

    Args:
        destination: Generated URDF path.
        mass: Provisional total cup mass [kg].
    """
    total_height = 0.225
    root = ET.Element("robot", {"name": "measured_cup"})
    link = ET.SubElement(root, "link", {"name": "cup"})
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": str(mass)})
    # Conservative cylinder inertia using the maximum measured radius.
    radius = 0.0475
    i_xy = mass * (3.0 * radius**2 + total_height**2) / 12.0
    i_z = 0.5 * mass * radius**2
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{i_xy:.9f}",
            "ixy": "0",
            "ixz": "0",
            "iyy": f"{i_xy:.9f}",
            "iyz": "0",
            "izz": f"{i_z:.9f}",
        },
    )

    # Coordinates are relative to the geometric center. Dimensions come from
    # the user's measurements: 7 cm lower body, 8 cm hold band, 9.5 cm lid.
    _add_cylinder(
        link,
        name="lower",
        radius=0.035,
        height=0.080,
        z=-0.0725,
        color="0.18 0.22 0.25 1",
    )
    _add_cylinder(
        link,
        name="holding_band",
        radius=0.040,
        height=0.125,
        z=0.0300,
        color="0.30 0.36 0.40 1",
    )
    _add_cylinder(
        link,
        name="lid",
        radius=0.0475,
        height=0.020,
        z=0.1025,
        color="0.08 0.45 0.70 1",
    )

    tree = ET.ElementTree(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _indent(tree)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def main() -> None:
    """Build both generated assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1_source", type=Path, default=DEFAULT_G1_SOURCE)
    parser.add_argument(
        "--cup_mass",
        type=float,
        default=0.40,
        help="Legacy hold-task cup mass in kilograms.",
    )
    parser.add_argument("--empty_cup_mass", type=float, default=0.1547)
    parser.add_argument("--filled_cup_mass", type=float, default=0.4491)
    args = parser.parse_args()
    generated = PROJECT_ROOT / "assets/generated"
    build_g1(args.g1_source, generated / "g1_29dof_collidable.urdf")
    build_cup(generated / "measured_cup.urdf", args.cup_mass)
    build_cup(generated / "measured_cup_empty.urdf", args.empty_cup_mass)
    build_cup(generated / "measured_cup_filled.urdf", args.filled_cup_mass)
    print(f"Wrote {generated / 'g1_29dof_collidable.urdf'}")
    print(f"Wrote {generated / 'measured_cup.urdf'}")
    print(f"Wrote {generated / 'measured_cup_empty.urdf'}")
    print(f"Wrote {generated / 'measured_cup_filled.urdf'}")


if __name__ == "__main__":
    main()
