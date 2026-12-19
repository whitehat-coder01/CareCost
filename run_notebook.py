"""Execute cells sequentially in a Python process, preserving authentic outputs."""
import nbformat, io, sys, traceback, base64
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import IPython.display as ipd
p=Path('CareCost_Complete.ipynb')
n=nbformat.read(p,as_version=4)
env={'__name__':'__main__'}
counter=0
for idx,cell in enumerate(n.cells):
    if cell.cell_type!='code': continue
    counter+=1
    print('Executing cell',idx,flush=True)
    outputs=[]; buf=io.StringIO()
    def flush():
        s=buf.getvalue()
        if s:
            outputs.append(nbformat.v4.new_output('stream',name='stdout',text=s))
            print(s,file=sys.__stdout__,end='',flush=True)
            buf.seek(0);buf.truncate(0)
    def display(*args,**kwargs):
        flush()
        for a in args:
            d={'text/plain':str(a)}
            if hasattr(a,'to_html'): d['text/html']=a.to_html()
            outputs.append(nbformat.v4.new_output('display_data',data=d))
    def show(*args,**kwargs):
        flush()
        for k in plt.get_fignums():
            b=io.BytesIO();plt.figure(k).savefig(b,format='png',dpi=110,bbox_inches='tight')
            outputs.append(nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':'<Matplotlib figure>'}))
    ipd.display=display; plt.show=show
    try:
        with redirect_stdout(buf),redirect_stderr(buf):
            exec(compile(cell.source,f'cell_{idx}','exec'),env)
    except Exception:
        flush()
        tb=traceback.format_exc(); print(tb, file=sys.__stdout__,flush=True)
        cell.outputs=outputs+[nbformat.v4.new_output('error',ename='ExecutionError',evalue=tb,traceback=tb.splitlines())]
        cell.execution_count=counter; nbformat.write(n,p); raise
    flush()
    cell.outputs=outputs;cell.execution_count=counter
    nbformat.write(n,p)
print('ALL CELLS COMPLETED',flush=True)
