#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "Python 가상환경이 없습니다. README.md의 설치 방법을 확인하세요."
    exit 1
fi
exec .venv/bin/python -m avatar_live.app
