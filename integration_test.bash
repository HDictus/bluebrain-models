srun --time=2:00:00 --pty --mem=0 --ntasks=1 --partition=hugemem --qos=hugemem --cpus-per-task=4 pytest tests/integration/integration_tests.py -n 4 $@
