#!/bin/bash
# Lightweight health probe: unlike /v1/models (metadata only), this sends a
# trivial real completion request, since that's what was found to hang while
# /v1/models kept responding normally -- a genuine inference-path check, not
# just a "the HTTP server process is alive" check.
source /Volumes/T7/navsim/env.sh 2>/dev/null
cd /Volumes/T7/oton

while true; do
  ok=$(python3 -c "
from openai import OpenAI
from harness import API_KEY, BASE_URL
client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=30.0, max_retries=0)
try:
    client.chat.completions.create(model='deepseek-v4-flash', messages=[{'role':'user','content':'Say OK.'}], max_tokens=10)
    print('HEALTHY')
except Exception as e:
    print(f'DOWN: {e}')
" 2>/dev/null)
  echo "$(date) : $ok"
  if [[ "$ok" == HEALTHY* ]]; then
    echo "$(date) : endpoint healthy again, relaunching perturbation_loop.sh"
    nohup ./perturbation_loop.sh >> results/perturbation_loop.log 2>&1 &
    disown
    break
  fi
  sleep 120
done
