import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import warnings
warnings.filterwarnings('ignore')

def dXdt(X, In, para):
    k1, k_1, k2, K, n, mode = para
    if mode == 'D':
        # D：反馈Hill，去磷酸线性
        hill = X**n/(K**n + X**n)
        phos = (k1*In + k2*hill)*(1-X)
        dephos = k_1 * X
    else:
        # E：反馈线性k2*X，去磷酸米氏X/(K+X)【关键修正】
        phos = (k1*In + k2 * X)*(1-X)
        dephos = k_1 * X/(K + X)
    return phos - dephos

# 导数（稳定性判定）同步修正
def deriv_dXdt(X, In, para):
    k1, k_1, k2, K, n, mode = para
    if mode == 'D':
        hill = X**n/(K**n+X**n)
        dh = n*K**n*X**(n-1)/(K**n+X**n)**2
        d_phos = -1*(k1*In + k2*hill) + k2*dh*(1-X)
        d_dephos = k_1
    else:
        # E导数
        d_phos = -1*(k1*In + k2*X) + k2*(1-X)
        d_dephos = k_1 * K / (K+X)**2
    return d_phos - d_dephos

def find_ss(In, para):
    res = []
    mode = para[-1]
    if mode == 'E':
        if In < 0.15:
            guesses = [1e-4, 0.08]
        elif 0.15 <= In <= 0.25:
            guesses = [0.02, 0.2, 0.75]
        else:
            guesses = [0.7, 0.92]
    else:
        guesses = [1e-4, 0.4, 0.98]
    for g in guesses:
        try:
            sol,_,ier,_ = fsolve(lambda x:dXdt(x,In,para),g,full_output=True,xtol=1e-6,maxfev=1000)
            x=sol[0]
            if 0<=x<=1 and abs(dXdt(x,In,para))<1e-6:
                if not any(np.isclose(x,r,atol=1e-3) for r in res):
                    res.append(x)
        except:
            continue
    return np.sort(res)

def bif_data(para):
    fine = np.linspace(0,0.4,600)
    coarse = np.linspace(0.4,1,200)
    In_arr = np.concatenate([fine,coarse])
    st,unst=[],[]
    for inp in In_arr:
        xs=find_ss(inp,para)
        for x in xs:
            dd=deriv_dXdt(x,inp,para)
            if dd<0:
                st.append([inp,x])
            else:
                unst.append([inp,x])
    return np.array(st),np.array(unst)

def draw_ax(ax,para,title):
    st,unst = bif_data(para)
    if len(st)>0:
        ax.plot(st[:,0],st[:,1],'b-',lw=2)
    if len(unst)>0:
        ax.plot(unst[:,0],unst[:,1],'w--',lw=2)
    if len(unst)>0:
        L,R = np.min(unst[:,0]),np.max(unst[:,0])
        ax.axvspan(L,R,alpha=0.22,color='#b39ddb')
        ax.text((L+R)/2,0.78,'Bistable',rotation=90,va='center',ha='center')
        ax.text((R+1)/2,0.83,'Monostable')
        if para[-1]=='E':
            ax.text(L/2,0.83,'Monostable')
    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)
    ax.set_xlabel('Input')
    ax.set_ylabel('Steady-state XP/Xtot')
    ax.set_title(title)
    ax.grid(alpha=0.3)

# 参数不变
para_D = [1.0, 1.0, 2.0, 0.5, 5, 'D']
para_E = [1.0, 0.3, 0.8, 0.01, 1, 'E']

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,6))
draw_ax(ax1,para_D,'Figure 3D')
draw_ax(ax2,para_E,'Figure 3E')
plt.tight_layout()
plt.show()