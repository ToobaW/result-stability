#!/bin/bash
# Does a check on a Slurm cluster give the same report as on one computer, also after an interruption?
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
cp "$here/../../examples/network/"{find_communities.py,check.toml,links.csv,organisations.csv} "$work"
cd "$work"
sed -i 's/^runs .*/runs = 40/' check.toml
wait_for() { while squeue -h -j "$1" | grep -q .; do sleep 1; done; }

echo "One computer, without the cluster"
result-stability run check.toml --jobs 1 > /dev/null && mv check_report.json alone.json && rm -r check_runs

echo "The cluster, stopped on the way"
result-stability slurm check.toml --tasks 2 --time 00:10:00 --memory 500M --partition normal --setup "export PATH=$PATH" > job.sh
job=$(sbatch --parsable job.sh)
until [ "$(find check_runs -name run.json 2> /dev/null | wc -l)" -ge 20 ]; do sleep 1; done
scancel "$job" && wait_for "$job"
before=$(find check_runs -name run.json | wc -l)
if result-stability report check.toml 2> message.txt; then echo "A report from half of the runs!"; exit 1; fi
cat message.txt

echo "The same job again, which does only what is missing"
touch marker
job=$(sbatch --parsable job.sh) && wait_for "$job"
after=$(find check_runs -name run.json | wc -l)
new=$(find check_runs -name run.json -newer marker | wc -l)
echo "$before runs were saved before the stop, $new were done after it, $after in all"
[ $((before + new)) = "$after" ] || [ $((before + new)) = $((after + 1)) ] || [ $((before + new)) = $((after + 2)) ]
result-stability report check.toml
cmp check_report.json alone.json && echo "The report is the same."
