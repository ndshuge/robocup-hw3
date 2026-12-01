import unittest
import numpy as np
import cv2
from hw3 import sobel, canny, harris, equalize

class Tests(unittest.TestCase):
    def test_sobel(self):
        img=np.tile(np.arange(20,dtype=float),(20,1))
        gx,gy=sobel(img)
        np.testing.assert_allclose(gx[1:-1,1:-1],8)
        np.testing.assert_allclose(gy[1:-1,1:-1],0)
    def test_canny(self):
        img=np.zeros((60,60),dtype=np.uint8)
        img[:,30:]=255
        edges=canny(img)
        self.assertGreater(np.count_nonzero(edges[:,28:32]),40)
        self.assertEqual(np.count_nonzero(canny(np.zeros_like(img))),0)
    def test_harris(self):
        img=np.zeros((60,60),dtype=np.uint8)
        img[15:45,15:45]=255
        r=harris(img)
        self.assertGreater(r[13:18,13:18].max(),0)
        self.assertLessEqual(r[25:35,25:35].max(),0)
    def test_equalize(self):
        img=np.array([[0,30,30,50],[120,180,255,255]],dtype=np.uint8)
        np.testing.assert_array_equal(equalize(img),cv2.equalizeHist(img))
        flat=np.full((5,5),42,dtype=np.uint8)
        np.testing.assert_array_equal(equalize(flat),flat)

if __name__=='__main__': unittest.main()
