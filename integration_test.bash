srun --time=2:00:00 --pty --mem=0 --ntasks=1 --partition=bigmem --qos=bigmem --cpus-per-task=8 pytest tests/integration/integration_tests.py -n 2 $@
