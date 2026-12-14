#!/bin/bash
# One-time download of lexical resources into data/lexical/ (run on a machine
# with internet, e.g. the cluster login node). wordfreq and the CMU dictionary
# ship inside their pip packages; only WordNet needs a download.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/lexical/nltk
python -c "import nltk; assert nltk.download('wordnet', download_dir='data/lexical/nltk', quiet=True)"
python -c "
import sys; sys.path.insert(0, 'src')
from conngen.verifier.wordplay import parse_category, fits
assert fits(parse_category('___BALL'), 'FIRE'), 'WordNet lookup failed'
print('lexical resources OK')
"
