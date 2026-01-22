import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
import numpy as np

def draw_gcn_css_architecture():
    """
    绘制 GCN-CSS (Spectrum Sensing 二分类) 的架构图
    风格参考用户提供的示例图。
    """
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # ================== 1. 输入数据 (Sensing Matrices) ==================
    # 绘制代表原始信号片段的堆叠矩形
    rect_params = [
        (0.5, 2.5, 2.0, 3.0, '#ffcccb'), # 底层 (浅红)
        (0.7, 2.7, 2.0, 3.0, '#ffb3b3'), # 中层
        (0.9, 2.9, 2.0, 3.0, '#ff9999')  # 顶层
    ]
    for x, y, w, h, color in rect_params:
        rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='black', facecolor=color, alpha=0.8)
        ax.add_patch(rect)
    
    ax.text(1.9, 2.0, "Sensing Matrices\n(Raw Signal Segments)", ha='center', va='top', fontsize=10)

    # 箭头 -> 图构建
    ax.arrow(3.1, 4.4, 0.8, 0, head_width=0.15, head_length=0.2, fc='black', ec='black')
    ax.text(3.5, 4.6, "Graph Const.", ha='center', va='bottom', fontsize=9)

    # ================== 2. 图构建与 GCN 层 ==================
    
    # 定义绘制图结构的辅助函数
    def draw_graph_in_box(ax, center_x, center_y, box_color, node_color, title, layer_idx=0):
        # 外框
        box = patches.Rectangle((center_x - 1.5, center_y - 1.5), 3.0, 3.0, 
                                linewidth=2, edgecolor=box_color, facecolor='none', linestyle='--')
        ax.add_patch(box)
        
        # 创建一个随机图来可视化
        # 随着层数增加，节点特征维数增加，用节点大小和连接紧密程度暗示
        np.random.seed(42 + layer_idx) # 固定随机种子保持形状一致
        G = nx.watts_strogatz_graph(n=12, k=4, p=0.3)
        pos = nx.spring_layout(G, center=(center_x, center_y), scale=0.8)
        
        # 绘制边 (GCN 聚合路径)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray', alpha=0.6, width=1.0)
        
        # 绘制节点
        # 随着层数增加，节点颜色加深，尺寸微增 (暗示特征维度增加)
        node_size = 300 + layer_idx * 50
        alpha_val = 0.7 + layer_idx * 0.1
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size, 
                               node_color=node_color, edgecolors='black', linewidths=1.0, alpha=alpha_val)
        
        ax.text(center_x, center_y - 1.8, title, ha='center', va='top', fontsize=10)

    # --- GCN Layer 1 (Input Graph / Low-level Feats) ---
    draw_graph_in_box(ax, 5.5, 4.4, '#ccccff', '#ccccff', "GCN Layer 1\n(Input Graph, 32 Units)", layer_idx=0)

    # 箭头 ->
    ax.arrow(7.2, 4.4, 0.8, 0, head_width=0.15, head_length=0.2, fc='black', ec='black')
    ax.text(7.6, 4.6, "GCN+ReLU", ha='center', va='bottom', fontsize=9)

    # --- GCN Layer 2 (Mid-level Feats) ---
    draw_graph_in_box(ax, 9.5, 4.4, '#ffffcc', '#ffffcc', "GCN Layer 2\n(64 Units)", layer_idx=1)

    # 箭头 ->
    ax.arrow(11.2, 4.4, 0.8, 0, head_width=0.15, head_length=0.2, fc='black', ec='black')
    ax.text(11.6, 4.6, "GCN+ReLU", ha='center', va='bottom', fontsize=9)

    # --- GCN Layer 3 (High-level Feats) ---
    draw_graph_in_box(ax, 13.5, 4.4, '#ffeb99', '#ffeb99', "GCN Layer 3\n(128 Units)", layer_idx=2)

    # 箭头 ->
    ax.arrow(15.2, 4.4, 0.8, 0, head_width=0.15, head_length=0.2, fc='black', ec='black')
    ax.text(15.6, 4.6, "Pooling", ha='center', va='bottom', fontsize=9)

    # ================== 3. 全局池化与输出 ==================

    # Global Pooling 节点 (聚合整张图)
    pool_circle = patches.Circle((16.8, 4.4), 0.5, linewidth=1.5, edgecolor='black', facecolor='#ffcccb')
    ax.add_patch(pool_circle)
    ax.text(16.8, 4.4, "Global\nPooling\n(Max)", ha='center', va='center', fontsize=9)

    # 箭头 ->
    ax.arrow(17.5, 4.4, 0.8, 0, head_width=0.15, head_length=0.2, fc='black', ec='black')
    ax.text(17.9, 4.6, "FC+Dropout", ha='center', va='bottom', fontsize=9)

    # 输出层 (Softmax, 2 Classes)
    # H1: Signal (红色)
    h1_circle = patches.Circle((19.2, 5.2), 0.4, linewidth=1.5, edgecolor='black', facecolor='#ff9999')
    ax.add_patch(h1_circle)
    ax.text(19.2, 5.2, "H1\n(Signal)", ha='center', va='center', fontsize=9, fontweight='bold')

    # H0: Noise (蓝色)
    h0_circle = patches.Circle((19.2, 3.6), 0.4, linewidth=1.5, edgecolor='black', facecolor='#99ccff')
    ax.add_patch(h0_circle)
    ax.text(19.2, 3.6, "H0\n(Noise)", ha='center', va='center', fontsize=9, fontweight='bold')
    
    # 连接线 (FC 到 输出)
    ax.plot([18.4, 18.8], [4.4, 5.2], 'k-', lw=1) # 到 H1
    ax.plot([18.4, 18.8], [4.4, 3.6], 'k-', lw=1) # 到 H0

    ax.text(19.2, 2.5, "Softmax Output\n(2-Class Spectrum Sensing)", ha='center', va='top', fontsize=10)

    # ================== 标题 ==================
    plt.title("GCN-CSS Architecture for Spectrum Sensing (Binary Classification)", fontsize=14, y=1.05)

    # 调整画布显示范围以包含最右侧元素
    ax.set_xlim(0, 20.5)

    # 保存并显示
    plt.tight_layout()
    plt.savefig('gcn_css_architecture.png', dpi=300, bbox_inches='tight')
    print("架构图已保存为: gcn_css_architecture.png")
    # plt.show() # 在服务器上运行时注释掉

if __name__ == "__main__":
    draw_gcn_css_architecture()