from pathlib import Path
import nbformat as nbf
import re
s=Path('study.py').read_text()
parts=re.split(r'^# %%(.*)\n',s,flags=re.M)
nb=nbf.v4.new_notebook()
for kind,src in zip(parts[1::2],parts[2::2]):
    nb.cells.append(nbf.v4.new_markdown_cell('\n'.join(x.removeprefix('# ').removeprefix('#') for x in src.strip().splitlines())) if '[markdown]' in kind else nbf.v4.new_code_cell(src.strip()))
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,'CareCost_Complete.ipynb')
