# Task 1 - Nearest Neighbour Search 
import math 
import time
import heapq
import sys
from tqdm import tqdm 

# Helper Funtions 
def euclidean(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

def load_points(filepath):
    points = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 3:
                points.append({
                    'id': int(parts[0]),
                    'x': float(parts[1]),
                    'y': float(parts[2])
                 })
    return points

# Algorithm 1: Sequential Search 
def sequential_scan(points, query):
    best_dist = float('inf')
    best_point = None 
    qx, qy = query['x'], query['y']
    for p in points:
        d = euclidean(qx, qy, p['x'], p['y'])
        if d < best_dist:
            best_dist = d
            best_point = p
    if best_point is None:
        raise ValueError(f"No points in dataset")
    return best_point

# R- Tree Construction 
B = 4
class Node(object): 
    def __init__(self):
        self.id = 0
        self.child_nodes = []
        # for leaf nodes
        self.data_points = []
        self.parent = None
        self.MBR = {'x1': float('inf'), 'y1': float('inf'),
                    'x2': float('-inf'), 'y2': float('-inf')}
            
    def perimeter(self):
        return (self.MBR['x2'] - self.MBR['x1']) + (self.MBR['y2'] - self.MBR['y1'])

    def is_overflow(self):
        if self.is_leaf():
            if len(self.data_points) > B: #Checking overflows of data points, B is the upper bound.
                return True
            else:
                return False
        else:
            if len(self.child_nodes) > B: #Checking overflows of child nodes, B is the upper bound.
                return True
            else:
                return False

    def is_root(self):
        if self.parent is None:
            return True
        else:
            return False

    def is_leaf(self):
        if len(self.child_nodes) == 0:
            return True
        else:
            return False
        
class RTree(object): #R tree class
    def __init__(self):
        self.root = Node() #Create a root
                  
    def insert(self, node, point): # insert p(data point) to u (MBR)
        if node.is_leaf(): 
            self.add_data_point(node, point) #add the data point and update the corresponding MBR
            if node.is_overflow():
                self.handle_overflow(node) #handel overflow for leaf nodes
        else:
            sub_node = self.choose_subtree(node, point) #choose a subtree to insert the data point to miminize the perimeter sum
            self.insert(sub_node, point) #keep continue to check the next layer recursively
            self.update_mbr(sub_node) #update the MBR for inserting the data point

    def add_data_point(self, node, data_point): #add data points and update the the MBRS
        node.data_points.append(data_point)
        if data_point['x'] < node.MBR['x1']:
            node.MBR['x1'] = data_point['x']
        if data_point['x'] > node.MBR['x2']:
            node.MBR['x2'] = data_point['x']
        if data_point['y'] < node.MBR['y1']:
            node.MBR['y1'] = data_point['y']
        if data_point['y'] > node.MBR['y2']:
            node.MBR['y2'] = data_point['y']

    def add_child(self, node, child):
        node.child_nodes.append(child) #add child nodes to the current parent (node) and update the MBRs. It is used in handeling overflows
        child.parent = node
        if child.MBR['x1'] < node.MBR['x1']:
            node.MBR['x1'] = child.MBR['x1']
        if child.MBR['x2'] > node.MBR['x2']:
            node.MBR['x2'] = child.MBR['x2']
        if child.MBR['y1'] < node.MBR['y1']:
            node.MBR['y1'] = child.MBR['y1']
        if child.MBR['y2'] > node.MBR['y2']:
            node.MBR['y2'] = child.MBR['y2']
    # return the child whose MBR requires the minimum increase in perimeter to cover p

    # return the child whose MBR requires the minimum increase in perimeter to cover p

    def handle_overflow(self, node):
        node1, node2 = self.split(node) #u1 u2 are the two splits returned by the function "split"
        # if u is root, create a new root with s1 and s2 as its' children
        if node.is_root():
            new_root = Node()
            self.add_child(new_root, node1)
            self.add_child(new_root, node2)
            self.root = new_root
            self.update_mbr(new_root)
        # if u is not root, delete u, and set s1 and s2 as u's parent's new children
        else:
            parent = node.parent
            # copy the information of s1 into u
            parent.child_nodes.remove(node)
            self.add_child(parent, node1) #link the two splits and update the corresponding MBR
            self.add_child(parent, node2)
            if parent.is_overflow(): #check the parent node recursively
                self.handle_overflow(parent)


    def choose_subtree(self, node, point): 
        if node.is_leaf(): #find the leaf and insert the data point
            return node
        else:
            min_increase = sys.maxsize #set an initial value
            best_child = None
            for child in node.child_nodes: #check each child to find the best node to insert the point 
                if min_increase > self.peri_increase(child, point):
                    min_increase = self.peri_increase(child, point)
                    best_child = child
            return best_child

    def peri_increase(self, node, point): # calculate the increase of the perimeter after inserting the new data point
        # new perimeter - original perimeter = increase of perimeter
        origin_mbr = node.MBR
        x1, x2, y1, y2 = origin_mbr['x1'], origin_mbr['x2'], origin_mbr['y1'], origin_mbr['y2']
        increase = (max([x1, x2, point['x']]) - min([x1, x2, point['x']]) +
                    max([y1, y2, point['y']]) - min([y1, y2, point['y']])) - node.perimeter()
        return increase

            
    def split(self, node): #split a node into two nodes 
        # split u into s1 and s2
        best_s1 = Node()
        best_s2 = Node()
        best_perimeter = sys.maxsize
        # u is a leaf node
        if node.is_leaf():
            m = node.data_points.__len__()
            # create two different kinds of divides
            divides = [sorted(node.data_points, key=lambda data_point: data_point['x']),
                       sorted(node.data_points, key=lambda data_point: data_point['y'])] #sorting the points based on X dimension and Y dimension
            for divide in divides:
                for i in range(math.ceil(0.4 * B), m - math.ceil(0.4 * B) + 1): #check the combinations to find a near-optimal one
                    s1 = Node()
                    s1.data_points = divide[0: i]
                    self.update_mbr(s1)
                    s2 = Node()
                    s2.data_points = divide[i: divide.__len__()]
                    self.update_mbr(s2)
                    if best_perimeter > s1.perimeter() + s2.perimeter(): 
                        best_perimeter = s1.perimeter() + s2.perimeter()
                        best_s1 = s1
                        best_s2 = s2

        # u is a internal node
        else:
            # create four different kinds of divides
            m = node.child_nodes.__len__()
            divides = [sorted(node.child_nodes, key=lambda child_node: child_node.MBR['x1']), #sorting based on MBRs
                       sorted(node.child_nodes, key=lambda child_node: child_node.MBR['x2']),
                       sorted(node.child_nodes, key=lambda child_node: child_node.MBR['y1']),
                       sorted(node.child_nodes, key=lambda child_node: child_node.MBR['y2'])]
            for divide in divides:
                for i in range(math.ceil(0.4 * B), m - math.ceil(0.4 * B) + 1): #check the combinations
                    s1 = Node()
                    s1.child_nodes = divide[0: i]
                    self.update_mbr(s1)
                    s2 = Node()
                    s2.child_nodes = divide[i: divide.__len__()]
                    self.update_mbr(s2)
                    if best_perimeter > s1.perimeter() + s2.perimeter():
                        best_perimeter = s1.perimeter() + s2.perimeter()
                        best_s1 = s1
                        best_s2 = s2

        for child in best_s1.child_nodes:
            child.parent = best_s1
        for child in best_s2.child_nodes:
            child.parent = best_s2

        return best_s1, best_s2

        
    def update_mbr(self, node): #update MBRs when forming a new MBR. It is used in checking the combinations and update the root
        x_list = []
        y_list = []
        if node.is_leaf():
            x_list = [point['x'] for point in node.data_points]
            y_list = [point['y'] for point in node.data_points]
        else:
            x_list = [child.MBR['x1'] for child in node.child_nodes] + [child.MBR['x2'] for child in node.child_nodes]
            y_list = [child.MBR['y1'] for child in node.child_nodes] + [child.MBR['y2'] for child in node.child_nodes]
        new_mbr = {
            'x1': min(x_list),
            'x2': max(x_list),
            'y1': min(y_list),
            'y2': max(y_list)
        }
        node.MBR = new_mbr    
    
def build_rtree(points):
        rtree = RTree()
        for p in points:
            rtree.insert(rtree.root, p)
        return rtree
    
    # Algorithm 2: BaB Search 

def min_dist_point_to_mbr(px, py, mbr):
        cx = max(mbr['x1'], min(px, mbr['x2']))
        cy = max(mbr['y1'], min(py, mbr['y2']))
        return euclidean(px, py, cx, cy)
    
def bab_search(rtree, query):
        qx, qy = query['x'], query['y']
        best_dist = float('inf')
        best_point = None
        counter = 0
        heap = []
        root_dist = min_dist_point_to_mbr(qx, qy, rtree.root.MBR)
        heapq.heappush(heap, (root_dist, counter, rtree.root, False))
        while heap:
           dist, _, obj, is_point = heapq.heappop(heap)
           if dist >= best_dist:
                break
           if is_point:
                best_dist = dist
                best_point = obj
                break
           else:
                node = obj
                if node.is_leaf():
                    for p in node.data_points:
                        d = euclidean(qx, qy, p['x'], p['y'])
                        if d < best_dist:
                            counter += 1
                            heapq.heappush(heap, (d, counter, p, True))
                else:
                    for child in node.child_nodes:
                        d = min_dist_point_to_mbr(qx, qy, child.MBR)
                        if d < best_dist:
                            counter += 1
                            heapq.heappush(heap, (d, counter, child, False))
        return best_point         

# Algorithm 3: BaB with Divide and Conquer

def bab_divide_and_conquer(rtree1, rtree2, query):
    nn1 = bab_search(rtree1, query)
    nn2 = bab_search(rtree2, query)
    qx, qy = query['x'], query['y']
    if nn1 is None:
        return nn2
    if nn2 is None:
        return nn1
    d1 = euclidean(qx, qy, nn1['x'], nn1['y'])
    d2 = euclidean(qx, qy, nn2['x'], nn2['y'])
    return nn1 if d1 <= d2 else nn2

# Load Data
shop_points = load_points("shop.txt")
print(f"Loaded {len(shop_points)} shop points")
queries = load_points("query_points.txt")
print(f"Loaded {len(queries)} queries\n")

# Run Algorithm 1: Sequential Scan

seq_results = []
t0 = time.time()
for q in tqdm(queries, desc="Sequential Scan"):
    nn = sequential_scan(shop_points, q)
    seq_results.append((q['id'], nn))
seq_time = time.time() - t0
print(f"Sequential Scan done in {seq_time:.4f} seconds\n")

# Run Algorithm 2: BaB
rtree_full = build_rtree(shop_points)
print("R-tree built.\n")

bab_results = []
t0 = time.time()
for q in tqdm(queries, desc="BaB Search"):
    nn = bab_search(rtree_full, q)
    bab_results.append((q['id'], nn))
bab_time = time.time() - t0
print(f"BaB done in {bab_time:.4f} seconds\n")


# Run Algorithm 3: Divide and Conquer

print("Building R-trees for Divide and Conquer...")
median_x = sorted(shop_points, key=lambda p: p['x'])[len(shop_points) // 2]['x']
subspace1 = [p for p in shop_points if p['x'] <= median_x]
subspace2 = [p for p in shop_points if p['x'] >  median_x]
print(f"Split at median x={median_x}: {len(subspace1)} points left, {len(subspace2)} points right")
rtree_s1 = build_rtree(subspace1)
rtree_s2 = build_rtree(subspace2)
print("Both R-trees built.\n")

dc_results = []
t0 = time.time()
for q in tqdm(queries, desc="Divide and Conquer"):
    nn = bab_divide_and_conquer(rtree_s1, rtree_s2, q)
    dc_results.append((q['id'], nn))
dc_time = time.time() - t0
print(f"Divide and Conquer done in {dc_time:.4f} seconds\n")

# Write all the results in one file 
with open("task1_output.txt", 'w') as f:

    f.write("Algorithm 1: Sequential Scan\n")
    for qid, nn in seq_results:
        f.write(f"id={nn['id']}, x={nn['x']}, y={nn['y']} for query {qid}\n")
    f.write(f"\nTotal running time for 200 queries: {seq_time:.4f} seconds\n\n")

    f.write("Algorithm 2: Branch and Bound (BaB)\n")
    for qid, nn in bab_results:
        f.write(f"id={nn['id']}, x={nn['x']}, y={nn['y']} for query {qid}\n")
    f.write(f"\nTotal running time for 200 queries: {bab_time:.4f} seconds\n\n")

    f.write("Algorithm 3: BaB with Divide and Conquer\n")
    for qid, nn in dc_results:
        f.write(f"id={nn['id']}, x={nn['x']}, y={nn['y']} for query {qid}\n")
    f.write(f"\nTotal running time for 200 queries: {dc_time:.4f} seconds\n\n")
