import math

from track_graph import neighbors, bfs_path, greedy_path


def test_neighbors():
    assert set(neighbors("J1")) == {"S", "D1", "J2"}
    assert set(neighbors("J2")) == {"J1", "D2", "J3"}
    assert set(neighbors("J3")) == {"J2", "D3", "G"}


def test_bfs_returns_200_cm_route():
    result = bfs_path("S", "G")
    assert result["path"] == ["S", "J1", "J2", "J3", "G"]
    assert math.isclose(result["distance_cm"], 200.0)
    assert result["explored"] == 8


def test_greedy_enters_d1_d2_then_reaches_goal_via_j3():
    result = greedy_path("S")

    assert result["reached_goal"] is True
    assert result["dead_ends_entered"] == ["D1", "D2"]
    assert result["visit_order"] == [
        "S",
        "J1",
        "D1",
        "J1",
        "J2",
        "D2",
        "J2",
        "J3",
        "G",
    ]
    assert result["visit_order"][-2:] == ["J3", "G"]
    assert result["backtracks"] == 2
    assert math.isclose(result["total_distance_cm"], 360.0)


def test_unknown_node_raises():
    try:
        neighbors("NOT_A_NODE")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unknown node")
