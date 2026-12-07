def test_backend_loads_with_requested_provider(backend, get_runner, cfg):
    r, spec = get_runner(backend), cfg["backends"][backend]
    if spec["kind"] == "ort":
        assert r.active[0] == spec["provider"]
    else:
        assert r.active == [f"torch:{spec['device']}"]
