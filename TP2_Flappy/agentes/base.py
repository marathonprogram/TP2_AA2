class Agent:
    def __init__(self, actions, game=None):
        self.actions = actions
        self.game = game

    def reset(self):
        pass

    def act(self, state):
        raise NotImplementedError