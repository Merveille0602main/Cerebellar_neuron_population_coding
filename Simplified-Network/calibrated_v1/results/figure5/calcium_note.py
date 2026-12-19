"""Illustration with the actual stored bins. No simulated interpolation."""
from draw import *

def note():
    with np.load(OUT/'off_318.npz') as z:
        assert z['probe_ids'][3]==6002
        vm=z['voltage_mV'][:,3]
        ci=z['probe_ca_10ms'][:,3,:].mean(1)
        np.testing.assert_allclose(ci[80:].mean(),z['ca_uM'][PROBE[3]].mean())
    t=np.arange(40000)*DT-500
    events=t[1:][(vm[:-1]<-20)&(vm[1:]>=-20)]
    events=events[events>0]
    count=int(np.sum(events<40))
    edges=np.arange(-800,501,10)
    fig=plt.figure(figsize=(13.2,7.1))
    label(fig,.03,.94,'GrC 6002    同一次刺激的胞体电压与树突游离钙',18,INK,True)
    label(fig,.969,.936,'校准版    /    完整阻断    /    种子 318',10.5,TINT,False,'right')
    rule(fig,.883)
    label(fig,.03,.833,'图 5a 按时间显示动作电位，图 5b 将刺激后 500 ms 内的树突钙信号汇总成一个平均值。',11,TINT)
    for j,y in enumerate([.525,.191]):
        ax=fig.add_axes([.102,y,.864,.251])
        style(ax)
        ax.set_xlim(-30,500)
        ax.set_xticks(np.arange(0,501,50))
        ax.axvspan(0,20,color='#FBE9D4')
        if j==0:
            ax.set_ylim(-73,52)
            ax.plot(t,vm,lw=1.0,color=GRAY)
            ax.set_ylabel('胞体膜电位（mV）')
            ax.set_yticks([-60,-30,0,30])
            for tt in PULSES-500:
                ax.plot([tt,tt],[44,50],color=GOLD,lw=1.2)
            ax.text(72,33,f'前 40 ms 内发放 {count} 次',fontsize=11,color=INK)
            ax.text(72,14,f'第 {count+1} 次放电出现在 {events[count]:.1f} ms',fontsize=10,color=TINT)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_ylim(0,max(ci[77:])*1.14)
            ax.set_yticks([0,2,4,6,8,10])
            ax.stairs(ci[77:],edges[77:],baseline=None,lw=1.55,color=TEAL)
            ax.stairs(ci[77:],edges[77:],baseline=0,fill=True,color=TEAL,alpha=.08)
            ax.set_ylabel('四根树突平均游离钙（μM）')
            ax.set_xlabel('相对首次 MF 刺激的时间（ms）',labelpad=5)
            ax.hlines(ci[80:].mean(),0,500,ls=(0,(4,3)),lw=1.3,color='#AA5323')
            ax.text(72,8.5,f'前 10 ms 的平均值为 {ci[80]:.2f} μM',fontsize=11,color=TEAL)
            ax.text(72,6.8,f'前 500 ms 的平均值为 {ci[80:].mean():.2f} μM',fontsize=11,color='#AA5323')
    rule(fig,.084)
    label(fig,.03,.046,'浅色区为 MF 爆发时段。下图每一阶为 10 ms 内四条树突的平均值，包含持续背景驱动，无法由此直接测定单个钙瞬变的衰减常数。',10,TINT)
    fig.savefig(OUT/'calcium_6002.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':note()
