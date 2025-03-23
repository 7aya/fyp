import unittest
import os

class TestPerformanceLogging(unittest.TestCase):
    def test_performance_log_file(self):
        self.assertTrue(os.path.exists("../logs/performance.log"), "Performance log file not found")

if __name__ == "__main__":
    unittest.main()
