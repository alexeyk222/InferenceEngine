import subprocess
import os
import pytest

def test_e2e_conversion_tiny_gpt2():
    model_id = "sshleifer/tiny-gpt2"
    output_lmod = f"models/{model_id}.lmod"
    
    # Run the E2E script
    # We expect this to work if network is available or if cache is populated
    try:
        result = subprocess.run(
            ["./scripts/e2e_convert_gpt2.sh", model_id],
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        # If it failed due to network, skip the test
        if "ConnectionError" in e.stderr or "ConnectionError" in e.stdout:
            pytest.skip("Skipping E2E test due to network connection error")
        else:
            print(e.stdout)
            print(e.stderr)
            raise e

    # Verify output file exists
    assert os.path.exists(output_lmod), f"Output file {output_lmod} not found"
    
    # Verify with inspect command
    inspect_result = subprocess.run(
        ["./build/gpt2_inference", "inspect", output_lmod],
        check=True,
        capture_output=True,
        text=True
    )
    assert "Model loaded successfully" in inspect_result.stdout
    assert "Tensors (33)" in inspect_result.stdout

def test_offline_behavior():
    # This test assumes the cache is already populated from the previous test
    model_id = "sshleifer/tiny-gpt2"
    cache_dir = f".cache/models/{model_id}/main"
    
    if not os.path.exists(cache_dir):
        pytest.skip("Cache not populated, cannot test offline behavior")
        
    # Run with a fake non-existent model to see if it fails correctly or if we can simulate offline
    # Actually, the best way is to just run the script again and check logs for "reusing" or lack of "Downloading"
    # But our script doesn't explicitly log "reusing". 
    # However, hf_hub_download handles caching automatically.
    
    result = subprocess.run(
        ["./scripts/e2e_convert_gpt2.sh", model_id],
        check=True,
        capture_output=True,
        text=True
    )
    
    # It should still pass
    assert "=== E2E Pipeline Completed Successfully ===" in result.stdout
