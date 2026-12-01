import pytest

from robot_sim.candidate_nav.action_plan import ACTION_PLAN_SPEC, validate_response
from robot_sim.candidate_nav.trajectory_policy import (
    approach_recovery_choices, extend_clear_approach, minimum_step_choices,
)
from robot_sim.tests.test_action_plan import observation, response


def checked_scene():
    return dict(action_spec=ACTION_PLAN_SPEC, heading_options=[
        dict(turn_degrees=22.5, turn_sweep_known_free=True),
        dict(turn_degrees=33.75, turn_sweep_known_free=True),
        dict(turn_degrees=45., turn_sweep_known_free=False),
    ])


def forward_segment():
    return [dict(translation_label='G', turn_actions=[], then_forward_steps=3)]


def test_minimum_starts_after_a_model_selected_forward_move():
    obs = checked_scene()
    labels = ['F', 'G', 'B', 'C', 'L', 'S']
    open_view = dict(scene_directions={'center': 'O'})
    assert minimum_step_choices([], labels, 3, obs, forward_segment(), **open_view) == labels
    assert minimum_step_choices(['C'], labels, 3, obs, forward_segment(), **open_view) == labels
    assert minimum_step_choices(['L'], labels, 3, obs, forward_segment(), **open_view) == labels
    assert minimum_step_choices(['G'], labels, 3, obs, forward_segment(), **open_view) == ['G']
    assert minimum_step_choices(['G', 'G'], labels, 3, obs, forward_segment(), **open_view) == ['G']
    assert minimum_step_choices(['G', 'G', 'G'], labels, 3, obs, forward_segment(), **open_view) == labels


def test_clearance_and_observation_boundary_can_end_the_plan():
    obs = checked_scene()
    open_view = dict(scene_directions={'center': 'O'})
    assert minimum_step_choices(['G'], ['L', 'S'], 3, obs, forward_segment(), **open_view) == ['S']
    assert minimum_step_choices(['G'], ['G', 'S'], 3, obs, forward_segment(),
                                distance_limit=.09, **open_view) == ['S']
    assert minimum_step_choices(['G'], ['F', 'G', 'R', 'S'], 3, obs, forward_segment(),
                                scene_directions={'center': 'B'}) == ['F', 'G', 'R', 'S']


def test_recovery_keeps_refresh_and_uses_checked_short_turns():
    obs = checked_scene()
    labels = ['S', 'B', 'C', 'L', 'R', 'D', 'F']
    assert approach_recovery_choices(labels, obs) == ['S', 'C', 'L', 'R', 'D', 'F']
    assert approach_recovery_choices(['S', 'B'], obs) == ['S', 'B']
    assert approach_recovery_choices(labels, obs, returned=True) == ['L', 'S']
    assert approach_recovery_choices(['F', 'B', 'R'], obs, returned=True) == ['S']


def test_budgeted_approach_can_fill_minimum_with_safe_small_steps():
    spec = ACTION_PLAN_SPEC
    assert extend_clear_approach('G', .15, forward_segment(), spec, [], 7) == ['G', 'F']
    assert extend_clear_approach('G', .15, forward_segment(), spec, [], 7, minimum=3) == ['G', 'G', 'G']
    assert extend_clear_approach('G', .14, forward_segment(), spec, [], 7, minimum=3) == ['G', 'G']


def test_old_server_or_unexplained_shortfall_is_rejected():
    obs = dict(observation(), min_trajectory_steps=3)
    plan = response(['forward', 'stop'])
    with pytest.raises(ValueError, match='minimum trajectory'):
        validate_response(plan, obs)
    plan['trajectory_minimum'] = dict(requested=3, planned_motion_steps=1,
                                      shortfall_reason='no_checked_continuation')
    validate_response(plan, obs)
    with pytest.raises(ValueError, match='minimum trajectory'):
        validate_response(dict(plan, trajectory_minimum=dict(requested=3, planned_motion_steps=2)), obs)
    with pytest.raises(ValueError, match='between 1 and'):
        validate_response(plan, dict(obs, min_trajectory_steps=6))


def test_valid_completion_does_not_move_to_fill_the_minimum():
    complete = response(['stop'], complete=True)
    complete['trajectory_minimum'] = dict(requested=4, planned_motion_steps=0, shortfall_reason='task_complete')
    validate_response(complete, dict(observation(), min_trajectory_steps=4))
