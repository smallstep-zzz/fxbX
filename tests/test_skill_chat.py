import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fxbex import skill_chat

SKILLS = Path(__file__).resolve().parents[1] / 'examples' / 'skills'


def scripted(*replies):
    queue = list(replies)
    return lambda messages: queue.pop(0)


def start(skills):
    return [{'role': 'system', 'content': skill_chat.system_prompt(skills)}, {'role': 'user', 'content': 'notes'}]


class SkillChat(unittest.TestCase):
    def setUp(self):
        self.skills = skill_chat.load_skills(SKILLS)

    def test_loads_skill_then_runs_command_in_its_folder(self):
        self.assertTrue(self.skills['meeting-notes']['description'])
        ran, messages = [], start(self.skills)
        chat = scripted('<think>hm</think>LOAD_SKILL: meeting-notes', 'RUN: ls', 'done')
        with mock.patch('builtins.print'):
            answer = skill_chat.turn(chat, messages, self.skills, run=lambda c, cwd: ran.append((c, cwd)) or 'ok')
        self.assertEqual(answer, 'done')
        self.assertEqual(ran, [('ls', self.skills['meeting-notes']['dir'])])
        self.assertTrue(any('Decisions' in m['content'] for m in messages))

    def test_no_command_without_a_loaded_skill(self):
        run = mock.Mock()
        self.assertEqual(skill_chat.turn(scripted('RUN: rm -rf x'), start(self.skills), self.skills, run=run), 'RUN: rm -rf x')
        run.assert_not_called()

    def test_command_needs_yes(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch('builtins.input', return_value=''):
            self.assertIn('refused', skill_chat.run_command('touch made', folder))
            self.assertFalse((Path(folder) / 'made').exists())


if __name__ == '__main__':
    unittest.main()
