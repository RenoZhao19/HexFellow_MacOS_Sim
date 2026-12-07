"""MuJoCo leaf driver for the shared MIT actuator protocol.

Arm effort is kp*(q_ref-q)+kd*(v_ref-v)+tau_ff, saturated at the same
configured device effort ceilings. Base, lift and jaws model SDK servo inputs.
"""
import threading
import time
from pathlib import Path
import numpy as np

from .reference import Receipt


class LiftPositionServo:
    """Model the lift SDK's position servo with a bounded velocity demand.

    PI velocity feedback rejects unmodeled carried loads. Damping is evaluated
    implicitly by MuJoCo; this is a motor model, never a joint-state clamp.
    Gains model an inner servo and are not measurements of the device firmware.
    """
    def __init__(self, model, data, mujoco, joint_name, speed_limit):
        if not np.isfinite(speed_limit) or speed_limit <= 0:
            raise ValueError('Lift speed limit must be finite and positive')
        joint = model.joint(joint_name)
        self.qpos = int(joint.qposadr[0])
        self.dof = int(joint.dofadr[0])
        self.actuator = model.actuator('position_'+joint_name).id
        self.speed_limit = float(speed_limit)
        self.position_gain = 100.
        self.velocity_gain = 50000.
        self.integral_gain = 250000.
        self.integral_force = 0.
        self.target = float(data.qpos[self.qpos])
        self.force_limits = model.actuator_forcerange[self.actuator].copy()
        # The source URDF's placeholder 10 N joint clamp must agree with the
        # explicit 1800 N assembly motor model, including gravity support.
        model.jnt_actfrclimited[joint.id] = True
        model.jnt_actfrcrange[joint.id] = self.force_limits
        model.actuator_gaintype[self.actuator] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[self.actuator] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[self.actuator] = 0.
        model.actuator_gainprm[self.actuator, 0] = 1.
        model.actuator_biasprm[self.actuator] = 0.
        model.actuator_biasprm[self.actuator, 2] = -self.velocity_gain
        model.actuator_ctrllimited[self.actuator] = False
        model.actuator_forcelimited[self.actuator] = True

    def step(self, data, dt):
        position = float(data.qpos[self.qpos])
        velocity = float(data.qvel[self.dof])
        desired_velocity = float(np.clip(self.position_gain*(self.target-position),
                                         -self.speed_limit, self.speed_limit))
        error = desired_velocity-velocity
        gravity = float(data.qfrc_bias[self.dof])
        force = gravity+self.velocity_gain*error+self.integral_force
        # Conditional integration avoids winding up against the motor effort cap.
        unconstrained_drive = desired_velocity+self.integral_force/self.velocity_gain
        drive_unsaturated = abs(unconstrained_drive) < self.speed_limit or error*unconstrained_drive < 0
        if drive_unsaturated and (self.force_limits[0] <= force <= self.force_limits[1] or error*force < 0):
            self.integral_force = float(np.clip(self.integral_force+self.integral_gain*error*dt,
                                               self.force_limits[0], self.force_limits[1]))
        drive_velocity = float(np.clip(desired_velocity+self.integral_force/self.velocity_gain,
                                       -self.speed_limit, self.speed_limit))
        data.ctrl[self.actuator] = gravity+self.velocity_gain*drive_velocity

    def metadata(self):
        return dict(mode='position_to_bounded_velocity_PI_force', speed_limit_m_s=self.speed_limit,
                    position_gain_s_inverse=self.position_gain, velocity_gain_ns_m=self.velocity_gain,
                    integral_gain_n_m=self.integral_gain, force_limits_n=self.force_limits.tolist(),
                    firmware_identified=False)


class SimulationPlant:
    def __init__(self, scene_path, output, *, submit_delay_s=0., effort_limits=None, profile=None,
                 lift_speed_limit_m_s=.025, realtime=True, left_gravity_compensation=True,
                 leader_arms=('left',)):
        if not np.isfinite(submit_delay_s) or submit_delay_s < 0:
            raise ValueError('Submission delay must be finite and nonnegative')
        if not realtime and submit_delay_s != 0:
            # Before the first accepted reference, physics and simulation time
            # remain stopped. A delay in that same clock could never expire.
            raise ValueError('Offline stepping requires zero submission delay')
        import mujoco
        from hexfellow_deploy.sim.scene import build_scene
        from hexfellow_deploy.sim.scene_config import load_scene
        from hexfellow_deploy.sim.sensors import EncoderReader
        from hexfellow_deploy.robot.assembly import JOINTS, BASE_JOINTS
        from hexfellow_deploy.robot.joints import LEFT, RIGHT
        from hexfellow_deploy.control.gripper import BinaryGripperServo
        self.mj = mujoco
        self.realtime = bool(realtime)
        Path(output).mkdir(parents=True, exist_ok=True)
        self.scene = build_scene(load_scene(scene_path), Path(output) / "plant.xml")
        self.model, self.data = self.scene.model, self.scene.data
        self.sensor = EncoderReader(self.model)
        self.arm_names = LEFT+RIGHT
        # Historical name: False removes gravity feedforward from every leader arm.
        self.left_gravity_compensation = left_gravity_compensation
        from .robot.joints import leader_arm_joints
        self.gravity_free_arm_joints = () if left_gravity_compensation else leader_arm_joints(leader_arms)
        if effort_limits is None or profile is None:
            raise ValueError('MIT simulation requires the shared deployment profile and effort limits')
        self.arm_ids = np.array([self.model.actuator('position_'+n).id for n in self.arm_names])
        self.model.body_gravcomp[:] = 0.
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.actuator_gaintype[self.arm_ids] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[self.arm_ids] = mujoco.mjtBias.mjBIAS_AFFINE
        self.model.actuator_gainprm[self.arm_ids] = 0.
        self.model.actuator_gainprm[self.arm_ids,0] = 1.
        self.model.actuator_biasprm[self.arm_ids] = 0.
        self.model.actuator_ctrllimited[self.arm_ids] = False
        self.model.actuator_forcelimited[self.arm_ids] = True
        self.model.actuator_forcerange[self.arm_ids] = np.column_stack((-np.asarray(effort_limits), effort_limits))
        self.lift_servo = LiftPositionServo(self.model, self.data, mujoco, JOINTS[0], lift_speed_limit_m_s)
        servo_profile = getattr(profile, 'mit_servo', None)
        if servo_profile is not None:
            self.model.actuator_biasprm[self.arm_ids, 1] = -np.asarray(servo_profile.kp)
            self.model.actuator_biasprm[self.arm_ids, 2] = -np.asarray(servo_profile.kd)
        # Persist the configured motor model, not build_scene's position-servo
        # template. Initial controls are motor inputs for a measured-pose hold;
        # the actual MIT frame replaces them before physics is enabled.
        arm_qpos = [int(self.model.joint(n).qposadr[0]) for n in self.arm_names]
        arm_dofs = [int(self.model.joint(n).dofadr[0]) for n in self.arm_names]
        mujoco.mj_forward(self.model, self.data)
        initial_ff = self.data.qfrc_bias[arm_dofs]
        initial_ff[[n in self.gravity_free_arm_joints for n in self.arm_names]] = 0.
        self.data.ctrl[self.arm_ids] = (-self.model.actuator_biasprm[self.arm_ids, 1]*self.data.qpos[arm_qpos]
            -self.model.actuator_biasprm[self.arm_ids, 2]*self.data.qvel[arm_dofs]+initial_ff)
        self.data.ctrl[self.lift_servo.actuator] = self.data.qfrc_bias[self.lift_servo.dof]
        self.model.key_ctrl[self.model.key('initial').id] = self.data.ctrl
        mujoco.mj_saveLastXML(str(Path(output)/'plant.xml'), self.model)
        # mj_saveLastXML only copies a subset of runtime model attributes back
        # into its source specification. Write the changed flags and force
        # limits explicitly, and retain the full compiled model as well.
        import xml.etree.ElementTree as ET
        tree = ET.parse(Path(output)/'plant.xml')
        for body in tree.findall('.//worldbody//body'):
            body.set('gravcomp', '0')
        for name in JOINTS:
            element = tree.find(f"./actuator/general[@name='position_{name}']")
            aid = self.model.actuator('position_'+name).id
            element.set('ctrllimited', 'false')
            element.set('forcelimited', 'true')
            element.set('forcerange', ' '.join(format(x, '.17g') for x in self.model.actuator_forcerange[aid]))
            element.set('gainprm', ' '.join(format(x, '.17g') for x in self.model.actuator_gainprm[aid]))
            element.set('biasprm', ' '.join(format(x, '.17g') for x in self.model.actuator_biasprm[aid]))
        lift_element = tree.find(f".//worldbody//joint[@name='{JOINTS[0]}']")
        lift_element.set('actuatorfrclimited', 'true')
        lift_element.set('actuatorfrcrange', ' '.join(format(x, '.17g') for x in self.lift_servo.force_limits))
        tree.write(Path(output)/'plant.xml', encoding='unicode')
        mujoco.mj_saveModel(self.model, str(Path(output)/'plant.mjb'))
        self.enabled = False
        self.have_reference = False
        from hexfellow_deploy.sim.recording import SceneRecorder
        self.recorder = SceneRecorder(self.scene, output, video=False, sensors=False)

        ###################### Importing Recorder and getting ready to record joints data #######################
        from .next.recorder import Recorder
        self.next_recorder = Recorder(self.arm_names)
        from .next.events import EpisodeLog, has_robot_contact
        self.next_has_robot_contact = has_robot_contact
        self.next_robot_geoms = np.array([body != 0 and not self.model.body(body).name.startswith('entity_')
                                         for body in self.model.geom_bodyid])
        self.next_events = EpisodeLog(Path(output)/'next_raw', self.arm_names, backend='simulation',
            metadata=dict(torque_source='MuJoCo qfrc_actuator after saturation; measured at physics state',
                          controller_mode='unspecified', qp_enabled=None,
                          command_generated_clock='host_monotonic' if self.realtime else 'simulation',
                          command_submit_clock='simulation', feedback_clock='simulation',
                          contact_definition='penetrating geometry contacts involving robot bodies'))
        self.next_position_bounds = self.model.jnt_range[[self.model.joint(n).id for n in self.arm_names]].copy()
        self.next_velocity_limits = (np.asarray(profile.arm_velocity_rad_s)
                                     if hasattr(profile, 'arm_velocity_rad_s') else None)
        self.next_mit = None
        self.next_command_id = None
        self.next_target = None
        self.next_applied_s = None
        self.next_command_target = None
        self.next_output = Path(output) / "next_data.npz" # this / joins path since left side is a Path object

        # MuJoCo stores positions and velocities in different arrays.
        # Indicies of where the position of each joints are stored
        self.next_qpos_indices = np.array(arm_qpos)

        # Indicies of where the velocity of each joints are stored
        self.next_dof_indices = np.array(arm_dofs)

        self.next_q_cmd = None
        self.next_steps = 0

        # Record once every 0.01 seconds of simulated time: 100 Hz.
        # dt is how fast the physics step updates (ex: 1 miliseconds, 2 miliseconds...)
        dt = float(self.model.opt.timestep)
        # Since we want to record 100 times every simulated seconds
        # we can get how frequent we are recording (ex: dt = 2 miliseconds, next_stride = 5, record once every 5 step or record every 10 miliseconds)
        # 1 sec = 1000 miliseconds so record every 10 miliseconds
        # Think like dt(timestep) * stride = how frequently I'm sampling
        self.next_stride = round(0.01 / dt)

        if self.next_stride < 1 or not np.isclose(self.next_stride * dt, 0.01):
            raise ValueError("100 Hz recording requires a compatible physics timestep")

        ###################################################################################

        from .physics_audit import PhysicsAudit
        self.physics_audit = PhysicsAudit(self.model, self.data)
        self.max_torque = np.zeros(14)
        self.max_lift_speed = 0.
        self.joints, self.base_joints = JOINTS, BASE_JOINTS
        self.stop_event = threading.Event()
        self.pending = None
        self.receipt = None
        self.error = None
        self.submit_delay = submit_delay_s
        self.grippers = {(s, jaw): BinaryGripperServo(0.,
            float(self.model.actuator_ctrlrange[self.model.actuator(f"position_{s}_jaw_{jaw}").id, 1]),
            float(self.data.sensordata[self.sensor.jaws[s][i]]), 1.)
            for s in ("left", "right") for i, jaw in enumerate(("positive", "negative"))}
        self.gripper_request = dict(left=None, right=None)
        self.base_request = np.zeros(3)
        self._capture()
        self.thread = None
        if self.realtime:
            self.thread = threading.Thread(target=self._run, name="mujoco-plant", daemon=True)
            self.thread.start()

    def clock(self):
        return time.monotonic() if self.realtime else float(self.data.time)

    def _capture(self):
        measured = self.sensor.read(self.data.sensordata, self.clock())
        # Plant coordinates go only to the renderer, never the policy topic.
        # effort_nm is the arm motor torque at this state (LEFT+RIGHT), the
        # simulated counterpart of SDK "eff"; only the NEXT sample log reads it.
        self.snapshot = dict(measured=measured, received={n: measured["timestamp_s"] for n in ("left","right","theta","base")}, sim_s=float(self.data.time),
                             qpos=self.data.qpos.tolist(), qvel=self.data.qvel.tolist(),
                             effort_nm=self.data.actuator_force[self.arm_ids].tolist())

    def _cycle(self):
        pending = self.pending
        if pending is not None and self.clock() >= pending[2]:
            sequence, command, _, mit = pending
            selected = mit.select(self.arm_names)
            self.model.actuator_biasprm[self.arm_ids,1] = -selected.kp
            self.model.actuator_biasprm[self.arm_ids,2] = -selected.kd
            self.data.ctrl[self.arm_ids] = selected.motor_input()
            #########################################################################
            # This remembers the target joint angles currently being sent to the motors.
            self.next_q_cmd = selected.position.copy()
            self.next_mit = selected
            self.next_command_id = sequence
            self.next_target = self.next_command_target.copy()
            self.next_applied_s = float(self.data.time)
            self.next_events.applied(sequence, self.next_applied_s)
            #########################################################################
            from hexfellow_deploy.robot.joints import LIFT
            self.lift_servo.target = command['joint_positions'][LIFT]
            self.have_reference = True
            self.base_request = np.asarray(command["base_velocity_body"])
            self.gripper_request = dict(command["gripper_open"])
            for (side, jaw), servo in self.grippers.items():
                self.data.ctrl[self.model.actuator(f"position_{side}_jaw_{jaw}").id] = servo.step(
                    self.gripper_request[side], .02)
            self.pending = None
            self.receipt = Receipt(sequence, self.clock(), "simulator_applied")
        yaw = self.data.qpos[self.model.joint(self.base_joints[2]).qposadr[0]]
        vx, vy, wz = self.base_request
        twist = (np.cos(yaw)*vx-np.sin(yaw)*vy, np.sin(yaw)*vx+np.cos(yaw)*vy, wz)
        for name, value in zip(self.base_joints, twist):
            self.data.ctrl[self.model.actuator("velocity_" + name).id] = value
        if not self.enabled or not self.have_reference:
            self._capture()
            return
        self.lift_servo.step(self.data, self.model.opt.timestep)
        self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        from hexfellow_deploy.sim.transport import check_numerics
        check_numerics(self.data)
        #########################################################################
        if self.next_q_cmd is not None:
            stamp = float(self.data.time)
            flags = dict(contact=self.next_has_robot_contact(self.data.contact, self.next_robot_geoms),
                saturated=bool(np.any(abs(self.data.actuator_force[self.arm_ids]) >=
                                      self.model.actuator_forcerange[self.arm_ids, 1]-1e-7)))
            arm_q = self.data.qpos[self.next_qpos_indices]
            flags['position_limit'] = bool(np.any(arm_q < self.next_position_bounds[:, 0]-1e-8) or
                                           np.any(arm_q > self.next_position_bounds[:, 1]+1e-8))
            flags['velocity_limit'] = bool(self.next_velocity_limits is not None and
                np.any(abs(self.data.qvel[self.next_dof_indices]) > self.next_velocity_limits+1e-8))
            for side, part in [('left', slice(0, 7)), ('right', slice(7, 14))]:
                self.next_events.feedback(arm=side, sample_time=stamp, receive_time=stamp,
                    q=self.data.qpos[self.next_qpos_indices][part],
                    qdot=self.data.qvel[self.next_dof_indices][part],
                    tau_motor=self.data.qfrc_actuator[self.next_dof_indices][part],
                    command_id=self.next_command_id, flags=flags)
            self.next_steps += 1

            # Because we want to record every multiple of stride step
            # Ex: Stride could be 5 meaning record every 5 physical step
            # If each physical step is 0.002 sec then recording at every 0.01 sec 100hz
            if self.next_steps % self.next_stride == 0:
                # Now we record the snap shoot robot data
                # Later we can save all the recording in the npz file using save() I wrote in recorder
                self.next_recorder.record(
                    time_s=float(self.data.time),
                    q=self.data.qpos[self.next_qpos_indices],
                    qdot=self.data.qvel[self.next_dof_indices],
                    q_cmd=self.next_q_cmd,
                    tau_motor=self.data.qfrc_actuator[self.next_dof_indices],
                    q_ref=self.next_mit.position, qdot_ref=self.next_mit.velocity,
                    tau_ff=self.next_mit.torque_ff, kp=self.next_mit.kp, kd=self.next_mit.kd,
                    q_target=self.next_target,
                    command_id_left=self.next_command_id, command_id_right=self.next_command_id,
                    feedback_time_left=stamp, feedback_time_right=stamp,
                    feedback_age_left=0., feedback_age_right=0.,
                    application_confirmed_left=True, application_confirmed_right=True,
                    t_applied=self.next_applied_s,
                    valid_mask=not any(flags.values()),
                )
        #########################################################################
        self.physics_audit.step(self.data)
        self.max_torque = np.maximum(self.max_torque, np.abs(self.data.actuator_force[self.arm_ids]))
        self.max_lift_speed = max(self.max_lift_speed, abs(float(self.data.qvel[self.lift_servo.dof])))
        self.recorder.step()
        self._capture()

    def _run(self):
        try:
            timestep = float(self.model.opt.timestep)
            deadline = time.monotonic()
            while not self.stop_event.is_set():
                # Keep an absolute schedule. Timed waits can wake several
                # milliseconds late on macOS; restarting a relative 2-ms wait
                # after every cycle would permanently slow the physical plant
                # while the controller continues advancing its wall-clock
                # references. Repay ordinary wakeup delay with full, unchanged
                # MuJoCo steps, checking cancellation between every step.
                lag = time.monotonic() - deadline
                if lag > .1:
                    raise RuntimeError(
                        f'Simulation physics fell {lag:.3f}s behind wall time; '
                        'stopping instead of replaying an unbounded backlog'
                    )
                self._cycle()
                deadline += timestep
                remaining = deadline - time.monotonic()
                if remaining > 0.:
                    self.stop_event.wait(remaining)
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"

    def acquire(self, *, startup_lift_m=None, progress=lambda report: None, stopped=lambda: False):
        from .startup_lift import LiftArrival, validate_target
        from hexfellow_deploy.robot.joints import LIFT
        validate_target(startup_lift_m)
        if not self.realtime and startup_lift_m is not None:
            raise ValueError('Offline startup lift motion requires an explicit stepped trajectory')
        self.enabled = True
        self.startup_lift_report = None
        if startup_lift_m is None:
            return
        arrival = LiftArrival(startup_lift_m, time.monotonic())
        arrival.report['initial_height_m'] = self.snapshot['measured']['joint_positions'][LIFT]
        self.startup_lift_report = arrival.report
        # Same bounded lift servo as normal actuation; arms retain the initial
        # measured-pose motor hold. Never teleport simulated joints.
        self.lift_servo.target = startup_lift_m
        self.have_reference = True
        while True:
            self.check()
            measured = self.snapshot['measured']
            if arrival.update(measured['joint_positions'][LIFT], measured['joint_velocities'][LIFT],
                              measured['timestamp_s'], time.monotonic(), stopped=stopped()):
                self.lift_servo.target = measured['joint_positions'][LIFT]
                arrival.report.update(phase='complete', locked_height_m=self.lift_servo.target)
                return
            progress(dict(arrival.report))
            time.sleep(.004)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def read(self):
        self.check()
        return self.snapshot["measured"]

    def submit(self, sequence, command, mit, *, created_s=None, received=None, measured=None, reference_velocity=None, q_target=None):
        if self.pending is not None:
            raise RuntimeError("An actuator reference is already pending")
        if mit is None:
            raise ValueError("A complete MIT reference is required for MIT simulation")
        selected = mit.select(self.arm_names)
        self.next_command_target = np.array(selected.position if q_target is None else q_target, copy=True)
        if self.next_command_target.shape != (14,) or not np.isfinite(self.next_command_target).all():
            raise ValueError('q_target must contain 14 finite joint positions')
        # Reference timestamp can be host monotonic in the live runtime; simulator
        # application/feedback clocks remain explicit simulation seconds.
        self.next_events.command(sequence, selected, float(self.data.time), self.next_command_target)
        self.pending = (sequence, command, self.clock() + self.submit_delay, mit)

    def advance(self, duration_s):
        """Deterministic offline stepping of the same MIT plant, with simulation time.

        This mode measures modeled tracking independently of OS scheduling. It
        is not wall-clock runtime or hardware evidence. Never call it while the
        real-time physics thread owns the plant.
        """
        if self.realtime:
            raise RuntimeError('advance requires realtime=False')
        if not self.enabled or (not self.have_reference and self.pending is None):
            raise RuntimeError('Acquire and submit a reference before advancing physics')
        count = round(duration_s / self.model.opt.timestep)
        if count < 1 or not np.isclose(count*self.model.opt.timestep, duration_s, atol=1e-10, rtol=0):
            raise ValueError('Duration must be a positive whole number of physics steps')
        for _ in range(count):
            self._cycle()
        return self.read()

    def acknowledgement(self, sequence):
        receipt = self.receipt
        return receipt if receipt is not None and receipt.sequence == sequence else None

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(2)
            if self.thread.is_alive():
                raise RuntimeError("Simulation plant did not close")
        self.next_events.event('stop', time_s=float(self.data.time)+float(self.model.opt.timestep))
        self.next_events.close()
        self.recorder.close()
        self.physics_audit.save(self.recorder.directory)
        import json
        (self.recorder.directory/'actuation.json').write_text(json.dumps(dict(
            mode='MIT', profile_torque_limits_nm=self.model.actuator_forcerange[self.arm_ids].tolist(),
            maximum_observed_torque_nm=self.max_torque.tolist(),
            maximum_observed_lift_speed_m_s=self.max_lift_speed,
            gravity_compensation=('arm_MIT_feedforward_and_lift_inner_servo' if self.left_gravity_compensation
                                  else 'lift_inner_servo_and_non_leader_arm_MIT_feedforward'),
            gravity_free_arm_joints=list(self.gravity_free_arm_joints),
            lift_servo=self.lift_servo.metadata()), indent=2))
        #####################################################################
        # If the samples are not empty then we save it 
        if self.next_recorder.samples:
            self.next_recorder.save(self.next_output)
        #####################################################################
