#!/bin/zsh
PYTHON=/Volumes/david/UV/Semestres/6to/ia/nn/.venv/bin/python3.11
PROJ=/Volumes/david/UV/Semestres/6to/ia/nn

case "$1" in
  train)    cd ~ && PYTHONPATH=$PROJ $PYTHON $PROJ/train.py "${@:2}" ;;
  eval)     cd ~ && PYTHONPATH=$PROJ $PYTHON $PROJ/evaluate.py "${@:2}" ;;
  predict)  cd ~ && PYTHONPATH=$PROJ $PYTHON $PROJ/predict.py "${@:2}" ;;
  *)
    echo "Uso: ./run.sh [train|eval|predict] [opciones]"
    echo ""
    echo "  ./run.sh train"
    echo "  ./run.sh train --epochs 10 --batch_size 128"
    echo "  ./run.sh eval"
    echo "  ./run.sh predict --items 461686 312728 --top_k 10"
    ;;
esac
