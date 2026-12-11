UMI GRIPPER v1.1 (ACTUATED): SIMULATION FILES
=============================================
2026-11-26

This folder has the v1.1 actuated UMI gripper in two forms:

  raw_urdf/   Onshape's own URDF export, unchanged.
              It is not ready for simulation as it stands (see section 3).
  mujoco/     A MuJoCo model (MJCF) built from that URDF, with the fixes applied.
              Use this one if you simulate in MuJoCo.

The gripper: two parallel fingers on a sheared linkage. Two Feetech STS3250 servos
drive the two finger hinges directly. Driving the two hinges sets both how far the
jaws open and the "shear": the whole finger plate yawing about the bearing.


1. QUICK START (MuJoCo 3.x / 4.x)
---------------------------------
  python -m mujoco.viewer --mjcf=mujoco/umi_gripper.xml        (left gripper)
  python -m mujoco.viewer --mjcf=mujoco/umi_gripper_right.xml  (right gripper, mirror image)

To drive it from code, set the two actuators (radians; both are position actuators):

  ctrl[left_servo]  = revolute_2 target
  ctrl[right_servo] = revolute_3 target

To command an opening o and a shear s (both in degrees):

  grip = 45.60 - o           (45.60 deg is where the pads meet)
  revolute_2 = radians(s - grip)
  revolute_3 = radians(s + grip)

  Example: o = 45, s = 0 is fully open (about 124 mm between the pads).
           o = 20 gives a 58 mm gap. o = 0 is closed.

You read the state the same way in reverse:

  opening = 45.60 - degrees(q3 - q2) / 2
  shear   = degrees(q2 + q3) / 2


2. THE MUJOCO MODEL (mujoco/)
-----------------------------
Files
  umi_gripper.xml        Left gripper.
  umi_gripper_right.xml  Right gripper: everything reflected across the gripper's
                         own symmetry plane. Its joint and actuator names are the
                         same as the left model's, and the same commands give the
                         mirrored motion.
  meshes/                198 STL files (visual meshes merged by link and colour,
                         plus convex hulls for collision).

Bodies (from the URDF links)
  root      Camera plate and camera, the bearing outer race, and the arm mount.
            This is the part you fix to the arm.
  b_plate   The plate that yaws for shear (revolute_1). It carries the servos,
            the encoders and the PCB.
  l_base, r_base
            The two fingers (revolute_2, revolute_3). Each ends in a blue pad.
  part_1_6, part_1_4
            The two gear bars (revolute_4, revolute_5).
  part_1_8, part_1_3, and the two spacer links
            The slider blocks (slider_1_1, slider_1) and their pins (revolute_7, revolute_8).

What was fixed compared with the raw URDF
  1. Closed loops: the URDF can only describe a tree, so the linkage loops are
     cut. This model closes them with three equality constraints:
       left_pin, right_pin  Each slider pin is held to its gear bar (connect).
       gears                The two gear bars counter-rotate (revolute_4 = -revolute_5).
     The URDF's dummy link "l_bar__1__loop_closure" is dropped.
     Shear (revolute_1) is not driven directly: it follows from the two hinge angles.
  2. Joint ranges: the URDF has 9 unlimited joints. Ranges here cover the
     linkage's whole reachable motion, plus 5 degrees of margin:
       revolute_1  +-54.7 deg (shear)
       revolute_2  -101.0 .. +20.0 deg
       revolute_3  -20.0 .. +101.0 deg
       revolute_4  -77.0 .. +5.2 deg
       revolute_5  -5.2 .. +77.0 deg
       slider_1, slider_1_1  0 .. 25.2 mm
     The two pin joints (revolute_7, revolute_8) are left free.
  3. Collision: the URDF has no collision geometry. This model adds convex hulls
     of the larger parts (on root, b_plate and the fingers, servos included).
     - The blue pads are the only finger-to-finger contact. A contact pair with
       a 1.6 mm margin stands in for the ~0.8 mm grip tape on each pad.
     - Pads: friction 1.2. Other parts: friction 0.6.
     - Contacts between root and the parts that move against it are excluded.
  4. Mass: the export's masses are far too light (84.5 g in total).
     - Everything except the servos is scaled by 3.507, the factor that matched
       the weighed v1 gripper.
     - Each servo is set to its datasheet mass, 74.5 g.
     - Total: 384.9 g. NOT YET WEIGHED: please weigh the real gripper.
  5. Actuators: STS3250 servos on revolute_2 and revolute_3.
     - Position control, kp 40 N.m/rad, kv 0.4.
     - Torque capped at 4.9 N.m (50 kg.cm stall at 12 V; rated 16 kg.cm).
     - The servo's no-load speed (~7.9 rad/s) is NOT enforced. MuJoCo's position
       actuators have no speed limit, so rate-limit your commands if you need it.
  6. Colours: the blue pads keep the export's colour (0.1725 0.5373 0.8235).

Sites (named frames you can read or attach to)
  tcp        Midway between the pads, on b_plate.
             Axes: x from the left pad to the right pad, y toward the camera side,
             z out along the fingers.
             It MOVES WITH SHEAR. At +-20 deg of shear it moves about 34 mm.
  tcp_fixed  The same point at zero shear with the jaws closed, held on root.
             It does not move with shear.
  arm_mount  Where the arm bracket attaches (section 4). Attach the arm here.
  arm_mount_insert_1, arm_mount_insert_2
             The two M4 heat-set inserts.

Also in each file
  - A floor at z = -0.25 m and two lights, for viewing on its own. Remove them
    when you attach the gripper to a robot.
  - "arm_bracket_indicator": a translucent orange plate showing where the arm
    bracket sits. Visual only: no mass, no contact.

Checks done (2026-11-26)
  - Linkage loop error under 0.5 mm while driven through open, closed and
    +-40 deg shear, and on a recorded light-bulb session replayed on both grippers.
  - The pads meet at 45.60 deg, the same as v1.
  - Squeezing past closed holds the pads together at about 2.35 N.m per servo.
  - No parts collide anywhere in the shear range.


3. THE RAW URDF (raw_urdf/)
---------------------------
  raw_urdf/urdf/v1_main_actuated.urdf   (meshes in raw_urdf/meshes/, paths are package://)

This is exactly what Onshape exported, with "Export rigid subassemblies as a single
link" on: 12 links, 11 moving joints, 820 visual meshes.

Before using it in any simulator, you will need to handle:
  - No <collision> elements at all. MuJoCo's URDF import, for one, builds
    collision only from those, so you'd get a gripper with no collision.
  - Loops: only the left loop appears, as the dummy joint "revolute_6_loop_closure".
    The right loop is missing completely. You must add both loop constraints
    yourself (see section 2, item 1; the pin anchors are in mujoco/umi_gripper.xml).
  - 9 joints are "continuous" (no limits). The sliders have placeholder
    effort and velocity of 1.
  - Masses are about 4.5x too light overall, and the servos are about 5 g each
    instead of 74.5 g.
  - The slider blocks weigh 0.00015 g, which makes simulations unstable.
    Give them a minimum mass.
  - No actuators or transmissions.
  - Colours are kept in the URDF, but MuJoCo's URDF import drops them.
  - The joint zero pose is the export pose: fully open (45.6 deg), sliders at
    the end of their travel.


4. ATTACHING TO AN ARM
----------------------
The arm bracket bolts up into the underside of the camera plate's tongue, the
part pointing back, away from the fingers. All values are in the root frame (mm):
  - Two M4 heat-set inserts at (+-9.0, 34.1). The mating face is at z = 46.0.
  - arm_mount (0, 34.1, 46.0) sits midway between the inserts. Its z axis points
    out of the gripper into the bracket.

On the Hexfellow arm (maver_x4_gp80.urdf, hexfellow-deploy-106 repo)
  The gripper uses Hexfellow's own wrist bracket on link_7, with their GP80
  adapter plate removed:
  - The two inserts take the outer two of the bracket's three holes, 9 mm apart.
  - The tongue's underside sits flat on the inner face of the bracket's 5 mm plate.
  - In link_7 coordinates:
      root origin = (-52.0, 0, 71.0) mm
      root axes:  x = -y7, y = -z7, z = +x7
  - Ready-made arm models are in ../umi_gripper_v1.1_mjcf/ :
      umi_on_hexfellow_arm.xml   one arm
      umi_dual_hexfellow.xml     the full robot, both arms

Mount strength note
  The bracket and tongue only overlap about 5 mm past the inserts.
  - A 20 N sideways push at the fingertips is about 2.7 N.m at the mount,
    roughly 540 N of pull on the inserts if the tongue levers about that edge.
  - The gripper's own weight is no problem (about 40 N on the inserts).


5. WHERE THIS CAME FROM
-----------------------
Built by tools/prep.py and tools/build.py in ../umi_gripper_v1.1_mjcf/ (see the
README.md there). To rebuild after a new Onshape export, run prep.py and then
build.py on the new URDF.
