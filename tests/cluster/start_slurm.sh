#!/bin/bash
# Turn this Ubuntu machine into a Slurm cluster with one machine, for testing only.
set -e
sudo apt-get update -qq && sudo apt-get install -y -qq slurm-wlm munge > /dev/null
name=$(hostname -s)
memory=$(($(free -m | awk 'NR == 2 { print $2 }') - 500))
sudo tee /etc/slurm/slurm.conf > /dev/null <<CONF
ClusterName=test
SlurmctldHost=$name
SlurmUser=root
PriorityType=priority/basic
ProctrackType=proctrack/pgid
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
ReturnToService=2
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
NodeName=$name CPUs=$(nproc) RealMemory=$memory State=UNKNOWN
PartitionName=normal Nodes=ALL Default=YES MaxTime=INFINITE State=UP
CONF
sudo mkdir -p /var/spool/slurmctld /var/spool/slurmd /run/munge && sudo chown munge:munge /run/munge
pgrep munged > /dev/null || sudo systemctl start munge 2> /dev/null || sudo runuser -u munge -- /usr/sbin/munged
sudo pkill -x slurmctld || true
sudo pkill -x slurmd || true
sleep 2
sudo slurmctld && sleep 2 && sudo slurmd && sleep 3
sinfo
