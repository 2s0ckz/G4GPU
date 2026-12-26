# iron.sh: the iron run of 200,000 on ba91, once, when out/gpu.first names P58 and no TIMING stands; HOLD goes away for it and comes back
cd /d/g4gpu/.claude/worktrees/agent-acc4563cc12e5824c/out/p58
while :; do
  who=""; until=0; read -r who until 2>/dev/null < /d/g4gpu/out/gpu.first
  if [ "$who" = P58 ] && [ "$(date +%s)" -lt "${until%%[!0-9]*}" ] && ! grep -qE 'TIMING|RATE' /d/g4gpu/out/gpu.lock 2>/dev/null; then break; fi
  [ "$(date +%H%M)" -gt 1130 ] && { echo "not named until 11:30"; exit 1; }
  sleep 5
done
B=$(md5sum /d/g4gpu/out/lead/ba91/exampleB1.exe | cut -c1-8); echo "$B $(date)"
rm -f HOLD; timeout 5400 bash pieces.sh iron.txt /d/g4gpu/out/lead/ba91 $B; touch HOLD; tail -1 pieces.csv
