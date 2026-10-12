import unittest
import numpy as np
import torch
from run_experiment import financial_graph, neighbor_mean, permuted_graph, preprocess, OneLayer


class FinancialGraphTests(unittest.TestCase):
    def test_nearest_neighbor_self_exclusion_and_temporal_boundary(self):
        x=np.array([[0.,0.],[1.,0.],[4.,0.],[.01,0.],[.02,0.]])
        years=np.array([2018,2018,2018,2020,2020])
        edges=financial_graph(x,years,np.ones(5,bool),1)
        self.assertEqual(set(map(tuple,edges.T)),{(1,0),(0,1),(1,2),(4,3),(3,4)})

    def test_incomplete_node_retained_without_similarity_edges(self):
        x=np.array([[0.],[1.],[2.]])
        edges=financial_graph(x,np.ones(3,int),np.array([True,True,False]),1)
        self.assertNotIn(2,edges)
        neighbors=neighbor_mean(x,edges)
        np.testing.assert_array_equal(neighbors[2],x[2])

    def test_train_only_preprocessing(self):
        raw=np.array([[0.,1.],[2.,3.],[100.,np.nan]])
        a,state=preprocess(raw,np.array([0,1]),[0.,1.])
        changed=raw.copy()
        changed[2]=[1e9,-1e9]
        _,other=preprocess(changed,np.array([0,1]),[0.,1.])
        self.assertEqual(state,other)
        np.testing.assert_array_equal(a[:2],np.array([[-1.,-1.],[1.,1.]]))

    def test_one_company_hop(self):
        torch.manual_seed(17)
        x=np.array([[0.,1.],[2.,3.],[4.,5.]])
        edges=np.array([[0,1],[1,2]])
        net=OneLayer(2,3).eval()
        a=net(torch.tensor(x,dtype=torch.float32),torch.tensor(neighbor_mean(x,edges),dtype=torch.float32))
        changed=x.copy()
        changed[0]+=100
        b=net(torch.tensor(changed,dtype=torch.float32),torch.tensor(neighbor_mean(changed,edges),dtype=torch.float32))
        self.assertEqual(a[2].item(),b[2].item())

    def test_permutation_preserves_each_nodes_degrees(self):
        x=np.arange(24,dtype=float).reshape(12,2)
        years=np.r_[np.ones(6,int),np.ones(6,int)*2]
        complete=np.ones(12,bool)
        edges=financial_graph(x,years,complete,2)
        perm=permuted_graph(edges,years,complete,17)
        for axis in (0,1):
            np.testing.assert_array_equal(np.bincount(edges[axis],minlength=12),np.bincount(perm[axis],minlength=12))
        self.assertTrue(np.all(years[perm[0]]==years[perm[1]]))
        self.assertTrue(np.any(edges!=perm))


if __name__=='__main__':
    unittest.main()
