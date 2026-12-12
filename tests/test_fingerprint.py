from perfhound.fingerprint import host_type

FAST = {"cloud": "CLOUD_PROVIDER_AZURE", "region": "ca", "cpu_vendor": "AuthenticAMD", "cpu_mhz": 3294,
        "cpu_flags_hash": "ab12cd34", "logical_cpus": 17, "mem_bytes": 970_000_000_000,
        "gpus": [{"name": "NVIDIA A10", "uuid": "GPU-1", "max_clock_mhz": "1695"}]}


def test_same_kind_of_host_despite_different_card_and_memory():
    other = FAST | {"mem_bytes": 180_000_000_000,
                    "gpus": [{"name": "NVIDIA A10", "uuid": "GPU-2", "max_clock_mhz": "1695"}]}
    assert host_type(other) == host_type(FAST)


def test_different_cloud_or_gpu_clock_is_a_different_kind():
    assert host_type(FAST | {"cloud": "CLOUD_PROVIDER_OCI"}) != host_type(FAST)
    slower = FAST | {"gpus": [{"name": "NVIDIA A10", "uuid": "GPU-1", "max_clock_mhz": "1710"}]}
    assert host_type(slower) != host_type(FAST)


def test_tiny_cpu_speed_differences_are_the_same_kind():
    assert host_type(FAST | {"cpu_mhz": 3299}) == host_type(FAST | {"cpu_mhz": 3300})
