# spr.sh <case>...: 24 runs of one row in one process of Geant4, each with seeds of its own; one thread at Idle
export TMP="D:\\g4gpu\\out\\tmp\\p58" TEMP="D:\\g4gpu\\out\\tmp\\p58" G4FORCE_RUN_MANAGER_TYPE=MT G4FORCENUMBEROFTHREADS=1
cd /d/g4gpu/.claude/worktrees/agent-acc4563cc12e5824c/out/p58
for r in "$@"; do sh cpuok3.sh < /dev/null || exit 1
  cmd //c "start /low /wait /b gn\\run.bat $(cygpath -w "$PWD/spr/$r.mac")" > spr/$r.log 2>&1 < /dev/null; done
