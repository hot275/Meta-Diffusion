"""Render reported image grids from generated sample tensors, omitting refinement."""
REPORT_GRID_ROUTES=('no adaptation','reuse z_S','transport','target only','oracle','real target')

def render_strategy_grid(grid_rows,grid_real,k_grid,path):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[torch.cat(grid_rows[name],dim=0) for name in REPORT_GRID_ROUTES[:-1]]
    rows.append(torch.cat(grid_real,dim=0))
    n_show=min(8,rows[0].shape[0])
    fig,axes=plt.subplots(len(rows),n_show,squeeze=False,
                          figsize=(n_show*1.15,len(rows)*1.28))
    for r,(label,row) in enumerate(zip(REPORT_GRID_ROUTES,rows)):
        for c in range(n_show):
            ax=axes[r,c]
            ax.imshow(((row[c].permute(1,2,0)+1)/2).clamp(0,1).numpy())
            ax.set_xticks([]);ax.set_yticks([])
            if c==0:ax.set_ylabel(label,fontsize=8,rotation=0,ha='right',va='center')
    fig.suptitle(f'one shared initial noise down each column, K_T = {k_grid}; '
                 'the bottom row is real target data, not generated',fontsize=9)
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)
    return list(REPORT_GRID_ROUTES)
