import json
import csv
import heapq
import math
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# ========================= КЛАССЫ И СТРУКТУРЫ =========================

class DeliveryGraph:
    def __init__(self):
        self.nodes = {}  # {id: {'x': ..., 'y': ..., 'data': ...}}
        self.edges = {}  # {from_id: {to_id: weight}}

    def add_node(self, node_id, x, y, **data):
        self.nodes[node_id] = {'x': x, 'y': y, 'data': data}

    def add_edge(self, from_id, to_id, weight):
        if from_id not in self.edges:
            self.edges[from_id] = {}
        self.edges[from_id][to_id] = weight

    def get_neighbors(self, node_id):
        return self.edges.get(node_id, {}).items()

    def get_all_nodes(self):
        return list(self.nodes.keys())

# ========================= АЛГОРИТМЫ =========================

def dijkstra(graph, start, end=None):
    distances = {node: float('inf') for node in graph.get_all_nodes()}
    distances[start] = 0
    previous = {node: None for node in graph.get_all_nodes()}
    queue = [(0, start)]

    while queue:
        current_dist, current_node = heapq.heappop(queue)
        if current_dist > distances[current_node]:
            continue
        for neighbor, weight in graph.get_neighbors(current_node):
            dist = current_dist + weight
            if dist < distances[neighbor]:
                distances[neighbor] = dist
                previous[neighbor] = current_node
                heapq.heappush(queue, (dist, neighbor))

    if end is not None:
        path, node = [], end
        while node is not None:
            path.append(node)
            node = previous[node]
        path.reverse()
        return path, distances[end]
    return distances, previous

def floyd_warshall(graph):
    nodes = graph.get_all_nodes()
    dist = {u: {v: float('inf') for v in nodes} for u in nodes}
    next_ = {u: {v: None for v in nodes} for u in nodes}

    for u in nodes:
        dist[u][u] = 0
    for u in graph.edges:
        for v, w in graph.edges[u].items():
            dist[u][v] = w
            next_[u][v] = v

    for k in nodes:
        for i in nodes:
            for j in nodes:
                if dist[i][j] > dist[i][k] + dist[k][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
                    next_[i][j] = next_[i][k]

    return dist, next_

def reconstruct_path(next_, start, end):
    if next_[start][end] is None:
        return []
    path = [start]
    while start != end:
        start = next_[start][end]
        path.append(start)
    return path

def heuristic(a, b, graph):
    # Евклидово расстояние по координатам
    x1, y1 = graph.nodes[a]['x'], graph.nodes[a]['y']
    x2, y2 = graph.nodes[b]['x'], graph.nodes[b]['y']
    return math.hypot(x2 - x1, y2 - y1)

def a_star(graph, start, goal):
    open_set = [(0, start)]
    g_score = {node: float('inf') for node in graph.get_all_nodes()}
    g_score[start] = 0
    came_from = {}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, g_score[goal]

        for neighbor, weight in graph.get_neighbors(current):
            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal, graph)
                heapq.heappush(open_set, (f_score, neighbor))
    return [], float('inf')

# ========================= ВВОД ДАННЫХ =========================

def load_from_json(filename, graph):
    with open(filename) as f:
        data = json.load(f)
    for node in data.get('nodes', []):
        graph.add_node(node['id'], node['x'], node['y'], **node.get('data', {}))
    for edge in data.get('edges', []):
        graph.add_edge(edge['from'], edge['to'], edge['weight'])

def load_from_csv(filename, graph):
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['type'] == 'node':
                graph.add_node(row['id'], float(row['x']), float(row['y']))
            elif row['type'] == 'edge':
                graph.add_edge(row['from'], row['to'], float(row['weight']))

def manual_input(graph):
    print("Ввод узлов (id, x, y). Введите пустую строку для завершения.")
    while True:
        line = input("Узел (id,x,y): ").strip()
        if not line:
            break
        try:
            node_id, x, y = line.split(',')
            graph.add_node(node_id.strip(), float(x), float(y))
        except Exception as e:
            print("Ошибка ввода:", e)

    print("Ввод рёбер (from_id, to_id, weight). Введите пустую строку для завершения.")
    while True:
        line = input("Ребро (from,to,weight): ").strip()
        if not line:
            break
        try:
            from_id, to_id, weight = line.split(',')
            graph.add_edge(from_id.strip(), to_id.strip(), float(weight))
        except Exception as e:
            print("Ошибка ввода:", e)

# ========================= ВИЗУАЛИЗАЦИЯ =========================

def plot_graph(graph, route=None):
    plt.figure(figsize=(8, 6))
    for u in graph.edges:
        for v in graph.edges[u]:
            x1, y1 = graph.nodes[u]['x'], graph.nodes[u]['y']
            x2, y2 = graph.nodes[v]['x'], graph.nodes[v]['y']
            plt.plot([x1, x2], [y1, y2], 'k-', alpha=0.3)
            plt.text((x1+x2)/2, (y1+y2)/2, f"{graph.edges[u][v]:.1f}", fontsize=8)

    for node_id in graph.nodes:
        x, y = graph.nodes[node_id]['x'], graph.nodes[node_id]['y']
        plt.plot(x, y, 'bo')
        plt.text(x+0.1, y+0.1, node_id, fontsize=10)

    if route:
        xs, ys = [], []
        for node_id in route:
            x, y = graph.nodes[node_id]['x'], graph.nodes[node_id]['y']
            xs.append(x)
            ys.append(y)
        plt.plot(xs, ys, 'r-', linewidth=2)

    plt.title("Граф доставки")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.show()

def plotly_route(graph, route) -> None:
    edge_trace = go.Scatter(
        x=[], y=[], mode='lines', line=dict(width=1, color='#888'),
        hoverinfo='none'
    )
    for u in graph.edges:
        for v in graph.edges[u]:
            x0, y0 = graph.nodes[u]['x'], graph.nodes[u]['y']
            x1, y1 = graph.nodes[v]['x'], graph.nodes[v]['y']
            edge_trace['x'] += (x0, x1, None)
            edge_trace['y'] += (y0, y1, None)

    node_trace = go.Scatter(
        x=[], y=[], mode='markers+text',
        marker=dict(size=15, color='blue'),
        text=[], textposition="top center"
    )
    for node in graph.nodes:
        x, y = graph.nodes[node]['x'], graph.nodes[node]['y']
        node_trace['x'] += (x,)
        node_trace['y'] += (y,)
        node_trace['text'] += (node,)

    route_xs, route_ys = [], []
    if route:
        for node in route:
            x, y = graph.nodes[node]['x'], graph.nodes[node]['y']
            route_xs.append(x)
            route_ys.append(y)

    fig = go.Figure(data=[edge_trace, node_trace])
    if route:
        fig.add_trace(go.Scatter(
            x=route_xs,
            y=route_ys,
            mode='lines+markers',
            line=dict(color='red', width=3),
            marker=dict(size=15),
            name='Маршрут'
        ))
    fig.update_layout(title="Граф доставки", showlegend=False)
    fig.show()

# ========================= ИНТЕРФЕЙС =========================

def main():
    graph = DeliveryGraph()

    while True:
        print("\n=== МЕНЮ ===")
        print("1. Ввести данные вручную")
        print("2. Загрузить из JSON")
        print("3. Загрузить из CSV")
        print("4. Показать все узлы и рёбра")
        print("5. Найти кратчайший путь (Дейкстра)")
        print("6. Найти все кратчайшие пути (Флойд–Уоршелл)")
        print("7. Найти маршрут A*")
        print("8. Визуализировать граф")
        print("9. Визуализировать маршрут (Plotly)")
        print("0. Выход")

        choice = input("Выберите действие: ").strip()

        if choice == '1':
            manual_input(graph)

        elif choice == '2':
            filename = input("Введите имя JSON-файла: ").strip()
            try:
                load_from_json(filename, graph)
                print(f"Данные загружены из {filename}")
            except Exception as e:
                print("Ошибка загрузки:", e)

        elif choice == '3':
            filename = input("Введите имя CSV-файла: ").strip()
            try:
                load_from_csv(filename, graph)
                print(f"Данные загружены из {filename}")
            except Exception as e:
                print("Ошибка загрузки:", e)

        elif choice == '4':
            print("\nУзлы:")
            for nid, data in graph.nodes.items():
                print(f"{nid}: ({data['x']}, {data['y']})")
            print("\nРёбра:")
            for u in sorted(graph.edges):
                for v in sorted(graph.edges[u]):
                    print(f"{u} -> {v}: {graph.edges[u][v]}")

        elif choice == '5':
            start = input("Стартовый узел: ").strip()
            end   = input("Конечный узел: ").strip()
            if start not in graph.nodes or end not in graph.nodes:
                print("Узлы не найдены!")
                continue
            path, dist = dijkstra(graph, start, end)
            print(f"Путь: {' -> '.join(path)}")
            print(f"Расстояние: {dist}")

        elif choice == '6':
           (dist_matrix, next_matrix) = floyd_warshall(graph)
           start = input("Стартовый узел: ").strip()
           end   = input("Конечный узел: ").strip()
           if start not in dist_matrix or end not in dist_matrix:
               print("Узлы не найдены!")
               continue
           path = reconstruct_path(next_matrix, start, end)
           print(f"Путь: {' -> '.join(path)}")
           print(f"Расстояние: {dist_matrix[start][end]}")
           # Для всех пар — закомментировано для краткости

        elif choice == '7':
             start = input("Стартовый узел: ").strip()
             goal  = input("Конечный узел: ").strip()
             if start not in graph.nodes or goal not in graph.nodes:
                 print("Узлы не найдены!")
                 continue
             path, dist = a_star(graph, start, goal)
             print(f"Путь A*: {' -> '.join(path)}")
             print(f"Расстояние: {dist}")
             plotly_route(graph, path)
        elif choice == '8':
             plot_graph(graph)
        elif choice == '9':
             start = input("Стартовый узел маршрута: ").strip()
             end   = input("Конечный узел маршрута: ").strip()
             if start not in graph.nodes or end not in graph.nodes:
                 print("Узлы не найдены!")
                 continue

             # Пример: используем Дейкстру для построения маршрута для визуализации
             path,_ = dijkstra(graph, start, end)
             plotly_route(graph, path)
        elif choice == '0':
             break

if __name__ == "__main__":
    main()