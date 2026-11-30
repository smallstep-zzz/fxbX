import unittest

from fxbex.portal import tunnel_hint


class T(unittest.TestCase):
    def test_hint_only_in_ssh_session(self):
        self.assertIsNone(tunnel_hint(8000, {}))
        text = tunnel_hint(18765, {'SSH_CONNECTION': '1.2.3.4 5 6.7.8.9 22'})
        self.assertIn('ssh -N -L 18765:127.0.0.1:18765 <서버>', text)
        self.assertIn('http://127.0.0.1:18765/', text)
        self.assertIsNotNone(tunnel_hint(8000, {'SSH_TTY': '/dev/pts/0'}))


if __name__ == '__main__':
    unittest.main()
