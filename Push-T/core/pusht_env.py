import collections
import copy
from typing import Sequence, Tuple

import cv2
import gym
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
import shapely.geometry as sg
import skimage.transform as st

from gym import spaces
from pymunk.space_debug_draw_options import SpaceDebugColor
from pymunk.vec2d import Vec2d


positive_y_is_up: bool = False
"""Make increasing values of y point upwards.

When True::            When False::

    y                   +------ > x
    ^                   |
    |      . (3, 3)     |   . (2, 2)
    |                   |
    |   . (2, 2)        |      . (3, 3)
    |                   v
    +------ > x         y
"""

def to_pygame(p: Tuple[float, float], surface: pygame.Surface) -> Tuple[int, int]:
    """Convenience method to convert pymunk coordinates to pygame surface
    local coordinates.

    Note that in case positive_y_is_up is False, this function wont actually do
    anything except converting the point to integers.
    """
    if positive_y_is_up:
        return round(p[0]), surface.get_height() - round(p[1])
    else:
        return round(p[0]), round(p[1])


def light_color(color: SpaceDebugColor):
    color = np.minimum(1.2 * np.float32([color.r, color.g, color.b, color.a]), np.float32([255]))
    color = SpaceDebugColor(r=color[0], g=color[1], b=color[2], a=color[3])
    return color

class DrawOptions(pymunk.SpaceDebugDrawOptions):
    def __init__(self, surface: pygame.Surface) -> None:
        """Draw a pymunk.Space on a pygame.Surface object.

        Typical usage::

        >>> import pymunk
        >>> surface = pygame.Surface((10,10))
        >>> space = pymunk.Space()
        >>> options = pymunk.pygame_util.DrawOptions(surface)
        >>> space.debug_draw(options)

        You can control the color of a shape by setting shape.color to the color
        you want it drawn in::

        >>> c = pymunk.Circle(None, 10)
        >>> c.color = pygame.Color("pink")

        See pygame_util.demo.py for a full example

        Since pygame uses a coordiante system where y points down (in contrast
        to many other cases), you either have to make the physics simulation
        with Pymunk also behave in that way, or flip everything when you draw.

        The easiest is probably to just make the simulation behave the same
        way as Pygame does. In that way all coordinates used are in the same
        orientation and easy to reason about::

        >>> space = pymunk.Space()
        >>> space.gravity = (0, -1000)
        >>> body = pymunk.Body()
        >>> body.position = (0, 0) # will be positioned in the top left corner
        >>> space.debug_draw(options)

        To flip the drawing its possible to set the module property
        :py:data:`positive_y_is_up` to True. Then the pygame drawing will flip
        the simulation upside down before drawing::

        >>> positive_y_is_up = True
        >>> body = pymunk.Body()
        >>> body.position = (0, 0)
        >>> # Body will be position in bottom left corner

        :Parameters:
                surface : pygame.Surface
                    Surface that the objects will be drawn on
        """
        self.surface = surface
        super(DrawOptions, self).__init__()

    def draw_circle(
        self,
        pos: Vec2d,
        angle: float,
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p = to_pygame(pos, self.surface)

        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
        pygame.draw.circle(self.surface, light_color(fill_color).as_int(), p, round(radius-4), 0)

        circle_edge = pos + Vec2d(radius, 0).rotated(angle)
        p2 = to_pygame(circle_edge, self.surface)
        line_r = 2 if radius > 20 else 1
        # pygame.draw.lines(self.surface, outline_color.as_int(), False, [p, p2], line_r)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        pygame.draw.aalines(self.surface, color.as_int(), False, [p1, p2])

    def draw_fat_segment(
        self,
        a: Tuple[float, float],
        b: Tuple[float, float],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        r = round(max(1, radius * 2))
        pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
        if r > 2:
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:
                return
            scale = radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            orthog[0] = round(orthog[0] * scale)
            orthog[1] = round(orthog[1] * scale)
            points = [
                (p1[0] - orthog[0], p1[1] - orthog[1]),
                (p1[0] + orthog[0], p1[1] + orthog[1]),
                (p2[0] + orthog[0], p2[1] + orthog[1]),
                (p2[0] - orthog[0], p2[1] - orthog[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p1[0]), round(p1[1])),
                round(radius),
            )
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p2[0]), round(p2[1])),
                round(radius),
            )

    def draw_polygon(
        self,
        verts: Sequence[Tuple[float, float]],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        ps = [to_pygame(v, self.surface) for v in verts]
        ps += [ps[0]]

        radius = 2
        pygame.draw.polygon(self.surface, light_color(fill_color).as_int(), ps)

        if radius > 0:
            for i in range(len(verts)):
                a = verts[i]
                b = verts[(i + 1) % len(verts)]
                self.draw_fat_segment(a, b, radius, fill_color, fill_color)

    def draw_dot(
        self, size: float, pos: Tuple[float, float], color: SpaceDebugColor
    ) -> None:
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), p, round(size), 0)

def pymunk_to_shapely(body, shapes):
    geoms = list()
    for shape in shapes:
        if isinstance(shape, pymunk.shapes.Poly):
            verts = [body.local_to_world(v) for v in shape.get_vertices()]
            verts += [verts[0]]
            geoms.append(sg.Polygon(verts))
        else:
            raise RuntimeError(f'Unsupported shape type {type(shape)}')
    geom = sg.MultiPolygon(geoms)
    return geom

def _undamped_velocity(body, gravity, damping, dt):
    pymunk.Body.update_velocity(body, gravity, 1.0, dt)


class PushTEnv(gym.Env):
    """Push-T simulator (pymunk). Coordinates are env units, 0-512.

    Physics semantics that are easy to get wrong:

    * ``damping=None`` leaves ``space.damping = 0``. In pymunk that means each
      body keeps 0% of its velocity per second, so the block stops the instant
      it is released: the benchmark is quasi-static. ``damping=0.9`` gives an
      icy floor on which the pinned policies collapse.
    * The T's default ``center_of_gravity`` is already ``(0, 45)``, so
      ``block_cog=(0, 45)`` changes nothing. Use e.g. ``(0, 15)`` or ``(25, 45)``.
    * The agent is a KINEMATIC body tracked by a PD target with unlimited force,
      so block mass barely affects outcomes.
    * ``contact_friction=None`` (default) keeps every shape at pymunk's default
      friction of 0.0, which the pinned checkpoints depend on. Pass a float to
      set ``Shape.friction`` on the agent and block explicitly.
    * ``agent_force_limit`` / ``agent_max_speed`` / ``agent_mass`` (all ``None``
      by default) replace the kinematic pusher by a DYNAMIC body driven by a
      force-capped PD controller. With all three ``None`` the pusher and every
      pinned result are unchanged.
    * ``goal_pose=(x, y, theta)`` moves the goal (default (256, 256, pi/4)). The pinned
      policies condition only on agent and block pose, so another goal is out of support.
    * ``obstacle=(x, y, radius)`` adds a physical keep-out disc. ``info`` then
      carries ``obstacle_contact`` (agent and block contact counts this step).

    ``info`` also reports ``block_vel`` and ``block_angvel``, and ``contacts``:
    a list of ``{"pair": (name, name), "normal": (nx, ny), "point": (x, y)}``
    for the last control step. Use ``get_state()`` / ``set_state()`` / ``clone()``
    for simulator-in-the-loop planning; they include velocities.
    """
    AGENT_RADIUS = 15  # env units
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 10}
    reward_range = (0., 1.)

    def __init__(self,
            legacy=False,
            block_cog=None, damping=None,
            contact_friction=None,
            block_mass=None, restitution=None,
            agent_force_limit=None, agent_max_speed=None, agent_mass=None,
            obstacle=None, goal_pose=None,
            render_action=True,
            render_size=256,  # was previously 96
            reset_to_state=None
        ):
        self._seed = None
        self.seed()
        self.window_size = ws = 512  # The size of the PyGame window
        self.render_size = render_size
        self.sim_hz = 100
        # Local controller params.
        self.k_p, self.k_v = 100, 20    # PD control.z
        self.control_hz = self.metadata['video.frames_per_second']
        # legcay set_state for data compatiblity
        self.legacy = legacy

        # agent_pos, block_pos, block_angle
        self.observation_space = spaces.Box(
            low=np.array([0,0,0,0,0], dtype=np.float64),
            high=np.array([ws,ws,ws,ws,np.pi*2], dtype=np.float64),
            shape=(5,),
            dtype=np.float64
        )

        # positional goal for agent
        self.action_space = spaces.Box(
            low=np.array([0,0], dtype=np.float64),
            high=np.array([ws,ws], dtype=np.float64),
            shape=(2,),
            dtype=np.float64
        )

        self.block_cog = block_cog
        self.damping = damping
        self.contact_friction = contact_friction
        self.block_mass = block_mass
        self.restitution = restitution
        self.agent_force_limit = agent_force_limit
        self.agent_max_speed = agent_max_speed
        self.agent_mass = agent_mass
        # (x, y, radius) in env units, or None. A physical disc (see _setup).
        self.goal_pose_override = None if goal_pose is None else np.asarray(goal_pose, dtype=float)
        self.obstacle_spec = None if obstacle is None else tuple(float(v) for v in obstacle)
        self.render_action = render_action

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None
        self.screen = None

        self.space = None
        self.teleop = None
        self.render_buffer = None
        self.latest_action = None
        self.reset_to_state = reset_to_state

    def reset(self):
        seed = self._seed
        self._setup()
        self._apply_config()

        # use legacy RandomState for compatiblity
        state = self.reset_to_state
        if state is None:
            rs = np.random.RandomState(seed=seed)
            state = np.array([
                rs.randint(50, 450), rs.randint(50, 450),
                rs.randint(100, 400), rs.randint(100, 400),
                rs.randn() * 2 * np.pi - np.pi
                ])
        self._set_state(state)

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _apply_config(self):
        if self.block_cog is not None:
            self.block.center_of_gravity = self.block_cog
        if self.damping is not None:
            self.space.damping = self.damping
        if self.block_mass is not None:
            scale = float(self.block_mass) / self.block.mass
            self.block.moment = self.block.moment * scale
            self.block.mass = float(self.block_mass)
        if self.restitution is not None:
            for shape in (*self.agent.shapes, *self.block.shapes):
                shape.elasticity = float(self.restitution)

    def step(self, action):
        dt = 1.0 / self.sim_hz
        self.n_contact_points = 0
        self._contacts = []
        self._obstacle_contact = {'agent': 0, 'block': 0}
        n_steps = self.sim_hz // self.control_hz
        if action is not None:
            self.latest_action = action
            for i in range(n_steps):
                # Step PD control.
                # self.agent.velocity = self.k_p * (act - self.agent.position)    # P control works too.
                if self._dynamic_agent:
                    self._apply_agent_force(action)
                else:
                    acceleration = self.k_p * (action - self.agent.position) + self.k_v * (Vec2d(0, 0) - self.agent.velocity)
                    self.agent.velocity += acceleration * dt

                # Step physics.
                self.space.step(dt)
                if self._dynamic_agent:
                    self._cap_agent_speed()
                if self.obstacle is not None:
                    gap = np.linalg.norm(np.array(self.agent.position) - np.array(self.obstacle.position))
                    if gap < self.AGENT_RADIUS + self.obstacle_spec[2]:
                        self._obstacle_contact['agent'] += 1

        # compute reward
        goal_body = self._get_goal_pose_body(self.goal_pose)
        goal_geom = pymunk_to_shapely(goal_body, self.block.shapes)
        block_geom = pymunk_to_shapely(self.block, self.block.shapes)

        intersection_area = goal_geom.intersection(block_geom).area
        goal_area = goal_geom.area
        coverage = intersection_area / goal_area
        self.coverage = float(coverage)
        reward = np.clip(coverage / self.success_threshold, 0, 1)
        done = coverage > self.success_threshold
        terminated = done
        truncated = done

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def render(self, mode="rgb_array"):
        return self._render_frame(mode)

    def teleop_agent(self):
        TeleopAgent = collections.namedtuple('TeleopAgent', ['act'])
        def act(obs):
            act = None
            mouse_position = pymunk.pygame_util.from_pygame(Vec2d(*pygame.mouse.get_pos()), self.screen)
            if self.teleop or (mouse_position - self.agent.position).length < 30:
                self.teleop = True
                act = mouse_position
            return act
        return TeleopAgent(act)

    def _get_obs(self):
        obs = np.array(
            tuple(self.agent.position) \
            + tuple(self.block.position) \
            + (self.block.angle % (2 * np.pi),))
        return obs

    def _get_goal_pose_body(self, pose):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        # preserving the legacy assignment order for compatibility
        # the order here dosn't matter somehow, maybe because CoM is aligned with body origin
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _get_info(self):
        n_steps = self.sim_hz // self.control_hz
        n_contact_points_per_step = int(np.ceil(self.n_contact_points / n_steps))
        info = {
            'pos_agent': np.array(self.agent.position),
            'vel_agent': np.array(self.agent.velocity),
            'block_pose': np.array(list(self.block.position) + [self.block.angle]),
            'goal_pose': self.goal_pose,
            'n_contacts': n_contact_points_per_step,
            'coverage': getattr(self, 'coverage', None),
            'block_vel': np.array(self.block.velocity),
            'block_angvel': float(self.block.angular_velocity),
            'contacts': list(self._contacts)}
        if self.obstacle is not None:
            info['obstacle_contact'] = dict(self._obstacle_contact)
            info['obstacle_pose'] = np.array([*self.obstacle.position, self.obstacle_spec[2]])
        return info

    def _render_frame(self, mode):

        if self.window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        self.screen = canvas

        draw_options = DrawOptions(canvas)

        # Draw goal pose.
        goal_body = self._get_goal_pose_body(self.goal_pose)
        for shape in self.block.shapes:
            goal_points = [pymunk.pygame_util.to_pygame(goal_body.local_to_world(v), draw_options.surface) for v in shape.get_vertices()]
            goal_points += [goal_points[0]]
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        # Draw agent and block.
        self.space.debug_draw(draw_options)

        if mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # the clock is aleady ticked during in step for "human"

        img = np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action:
            if self.render_action and (self.latest_action is not None):
                action = np.array(self.latest_action)
                coord = (action / self.window_size * self.render_size).astype(np.int32)
                marker_size = int(8 /96 *self.render_size)
                thickness = int(1 / 96 * self.render_size)
                cv2.drawMarker(img, coord,
                    color=(255,0,0), markerType=cv2.MARKER_CROSS,
                    markerSize=marker_size, thickness=thickness)
        return img

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0,25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)

    def _shape_name(self, shape):
        if shape.body is self.agent:
            return 'agent'
        if shape.body is self.block:
            return 'block'
        if self.obstacle is not None and shape.body is self.obstacle:
            return 'obstacle'
        return 'wall'

    def _handle_collision(self, arbiter, space, data):
        points = arbiter.contact_point_set.points
        self.n_contact_points += len(points)
        pair = tuple(self._shape_name(shape) for shape in arbiter.shapes)
        normal = tuple(arbiter.contact_point_set.normal)
        for point in points:
            self._contacts.append({'pair': pair, 'normal': normal,
                                   'point': tuple(point.point_a)})

    def _handle_obstacle_collision(self, arbiter, space, data):
        # The agent is counted geometrically in step(): pymunk never collides a
        # kinematic body with another kinematic body, so the callback sees only the block.
        for shape in arbiter.shapes:
            if self._shape_name(shape) == 'block':
                self._obstacle_contact['block'] += 1

    def _apply_agent_force(self, action):
        err = np.asarray(action, dtype=float) - np.array(self.agent.position)
        vel = np.array(self.agent.velocity)
        force = self.agent.mass * (self.k_p * err - self.k_v * vel)
        if self.agent_force_limit is not None:
            norm = float(np.linalg.norm(force))
            if norm > self.agent_force_limit:
                force = force * (self.agent_force_limit / norm)
        self.agent.force = tuple(force)

    def _cap_agent_speed(self):
        if self.agent_max_speed is None:
            return
        vel = np.array(self.agent.velocity)
        speed = float(np.linalg.norm(vel))
        if speed > self.agent_max_speed:
            self.agent.velocity = tuple(vel * (self.agent_max_speed / speed))

    def set_obstacle_position(self, xy):
        """Move the obstacle disc (kinematic); a no-op without ``obstacle``."""
        if self.obstacle is not None:
            self.obstacle.position = tuple(float(v) for v in xy)

    # ---- state access (includes velocities) ----
    def get_state(self):
        state = {
            'agent_pos': tuple(self.agent.position), 'agent_vel': tuple(self.agent.velocity),
            'block_pos': tuple(self.block.position), 'block_angle': float(self.block.angle),
            'block_vel': tuple(self.block.velocity),
            'block_angvel': float(self.block.angular_velocity)}
        if self.obstacle is not None:
            state['obstacle_pos'] = tuple(self.obstacle.position)
        return state

    def set_state(self, state):
        """Restore a ``get_state()`` dict exactly (no physics step is taken)."""
        self.agent.position = state['agent_pos']
        self.agent.velocity = state['agent_vel']
        self.block.angle = state['block_angle']
        self.block.position = state['block_pos']
        self.block.velocity = state['block_vel']
        self.block.angular_velocity = state['block_angvel']
        if 'obstacle_pos' in state and self.obstacle is not None:
            self.obstacle.position = state['obstacle_pos']

    def clone(self):
        """Independent copy of the simulator, velocities included.

        Do not use ``copy.deepcopy(env)``: pymunk restores a body's position
        before its centre of gravity, so a copied block is displaced by the CoG
        offset (45 env units by default) on its first step. ``clone`` rebuilds
        the space from the same configuration and restores ``get_state()``.
        """
        twin = copy.copy(self)
        twin._setup()
        twin._apply_config()
        twin.set_state(self.get_state())
        twin.latest_action = self.latest_action
        return twin

    def _set_state(self, state):
        if isinstance(state, np.ndarray):
            state = state.tolist()
        pos_agent = state[:2]
        pos_block = state[2:4]
        rot_block = state[4]
        self.agent.position = pos_agent
        # setting angle rotates with respect to center of mass
        # therefore will modify the geometric position
        # if not the same as CoM
        # therefore should be modified first.
        if self.legacy:
            # for compatiblity with legacy data
            self.block.position = pos_block
            self.block.angle = rot_block
        else:
            self.block.angle = rot_block
            self.block.position = pos_block

        # Run physics to take effect
        self.space.step(1.0 / self.sim_hz)

    def _set_state_local(self, state_local):
        agent_pos_local = state_local[:2]
        block_pose_local = state_local[2:]
        tf_img_obj = st.AffineTransform(
            translation=self.goal_pose[:2],
            rotation=self.goal_pose[2])
        tf_obj_new = st.AffineTransform(
            translation=block_pose_local[:2],
            rotation=block_pose_local[2]
        )
        tf_img_new = st.AffineTransform(
            matrix=tf_img_obj.params @ tf_obj_new.params
        )
        agent_pos_new = tf_img_new(agent_pos_local)
        new_state = np.array(
            list(agent_pos_new[0]) + list(tf_img_new.translation) \
                + [tf_img_new.rotation])
        self._set_state(new_state)
        return new_state

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        self.teleop = False
        self.render_buffer = list()

        # Add walls.
        walls = [
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2)
        ]
        self.space.add(*walls)

        # Add agent, block, and goal zone.
        self._dynamic_agent = any(
            v is not None for v in (self.agent_force_limit, self.agent_max_speed, self.agent_mass))
        self.agent = self.add_circle((256, 400), 15, dynamic=self._dynamic_agent)
        self.block = self.add_tee((256, 300), 0)
        if self.contact_friction is not None:
            # friction lives on Shapes in pymunk, not on Bodies
            for shape in (*self.agent.shapes, *self.block.shapes):
                shape.friction = float(self.contact_friction)
        self.goal_color = pygame.Color('LightGreen')
        self.goal_pose = np.array([256,256,np.pi/4])  # x, y, theta (in radians)
        if self.goal_pose_override is not None:
            self.goal_pose = self.goal_pose_override.copy()

        self._contacts = []
        self._obstacle_contact = {'agent': 0, 'block': 0}
        self.obstacle = None
        if self.obstacle_spec is not None:
            x, y, radius = self.obstacle_spec
            self.obstacle = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            self.obstacle.position = (x, y)
            disc = pymunk.Circle(self.obstacle, radius)
            disc.collision_type = 2
            disc.color = pygame.Color('IndianRed')
            self.space.add(self.obstacle, disc)

        # Add collision handling
        self.space.on_collision(0, 0, post_solve=self._handle_collision)
        self.space.on_collision(0, 2, post_solve=self._handle_obstacle_collision)

        self.n_contact_points = 0
        self.max_score = 50 * 100
        self.success_threshold = 0.95    # 95% coverage.

    def _add_segment(self, a, b, radius):
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color('LightGray')    # https://htmlcolorcodes.com/color-names
        return shape

    def add_circle(self, position, radius, dynamic=False):
        if dynamic:
            mass = 1.0 if self.agent_mass is None else float(self.agent_mass)
            body = pymunk.Body(mass, float('inf'))  # no rotation
            # space.damping is 0 by default (quasi-static); a dynamic pusher must
            # not be damped to rest every step, as the kinematic one never is.
            body.velocity_func = _undamped_velocity
        else:
            body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        shape = pymunk.Circle(body, radius)
        shape.color = pygame.Color('RoyalBlue')
        self.space.add(body, shape)
        return body

    def add_box(self, position, height, width):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (height, width))
        body = pymunk.Body(mass, inertia)
        body.position = position
        shape = pymunk.Poly.create_box(body, (height, width))
        shape.color = pygame.Color('LightSlateGray')
        self.space.add(body, shape)
        return body

    def add_tee(self, position, angle, scale=30, color='LightSlateGray', mask=pymunk.ShapeFilter.ALL_MASKS()):
        mass = 1
        length = 4
        vertices1 = [(-length*scale/2, scale),
                                 ( length*scale/2, scale),
                                 ( length*scale/2, 0),
                                 (-length*scale/2, 0)]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [(-scale/2, scale),
                                 (-scale/2, length*scale),
                                 ( scale/2, length*scale),
                                 ( scale/2, scale)]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2
        body.position = position
        body.angle = angle
        self.space.add(body, shape1, shape2)
        return body
