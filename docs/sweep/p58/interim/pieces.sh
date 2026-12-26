# pieces.sh <pieces list> <folder of exampleB1.exe> <first 8 of its md5>: one piece after another, every one asks out/lead/card.sh for the card and gives it back.
# The macro is Geant4's own of the row (neut/mac) without its neutron switch, with the piece's seeds and events. Resumable: pieces.csv.
export TMP="D:\\g4gpu\\out\\tmp\\p58" TEMP="D:\\g4gpu\\out\\tmp\\p58"
cd /d/g4gpu/.claude/worktrees/agent-acc4563cc12e5824c/out/p58 || exit 1
. /d/g4gpu/out/lead/card.sh
BD=$2 BIN=$3
[ "$(md5sum $BD/exampleB1.exe | cut -c1-8)" = "$BIN" ] || { echo "not the binary"; exit 2; }
for v in $(env | grep -oE '^(G4GPU_|G4CASCADE_)[A-Za-z0-9_]*'); do unset "$v"; done
export CUDA_VISIBLE_DEVICES=1 G4GPU_HADRONIC_STAGE=final G4GPU_LOSS_TABLES=11.1.1 G4GPU_NEUTRONS=repaired
[ -f pieces.csv ] || echo "binary,key,piece,pieces,events,seed1,seed2,exit,wall_s,dose_gy,rms_gy,abandoned,gb_left,when" > pieces.csv
mkdir -p pc
while read -r k i c n a b w; do
  while :; do
    [ -e STOP_PIECES ] && { echo "stopped"; exit 0; }
    [ "$(grep -c "^$BIN,$k,$i,$c,$n,$a,$b,0," pieces.csv)" -ge 1 ] && break
    [ "$(grep -c "^$BIN,$k,$i,$c,$n,$a,$b," pieces.csv)" -ge 2 ] && break
    if [ -e HOLD ]; then sleep 5; continue; fi
    f=pc/${k}_${i}of${c}_$BIN
    { grep -vE 'neutronSeparate|setSeeds|printProgress|beamOn' neut/mac/g4_$k.mac; echo "/random/setSeeds $a $b"; echo "/run/printProgress $n"; echo "/run/beamOn $n"; } > $f.mac
    card_take "P58 $k $i/$c" 540 || continue
    if [ -e HOLD ]; then card_give; continue; fi
    t0=$(date +%s); m=$(cygpath -m "$PWD/$f.mac")
    (cd $BD && ./exampleB1.exe "$m") > $f.log 2> $f.err < /dev/null; rc=$?
    t1=$(date +%s); card_give
    d=$(perl -ne 'BEGIN{%u=(femtoGy=>1e-15,picoGy=>1e-12,nanoGy=>1e-9,microGy=>1e-6,milliGy=>1e-3,Gy=>1)} if(/Cumulated dose per run, in scoring volume :\s*(\S+)\s+(\S+)\s+rms\s*=\s*(\S+)\s+(\S+)/){$r=($1*$u{$2}).",".($3*$u{$4})} END{print $r // "NONE,NONE"}' $f.log)
    q=$(sed -n 's/^WARNING: \([0-9]*\) tracks abandoned.*/\1/p' $f.log | tail -1)
    g=$(grep -ohE '[0-9.]+ GB of [0-9.]+ GB left' $f.log | tail -1 | cut -d' ' -f1)
    echo "$BIN,$k,$i,$c,$n,$a,$b,$rc,$((t1-t0)),$d,${q:-0},$g,$(date '+%F %T')" >> pieces.csv
    sleep 10  # room for whoever polls
  done
done < "$1"
echo "PIECES DONE $1 $(date '+%F %T')" >> rows.done
