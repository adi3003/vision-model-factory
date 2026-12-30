"""One error type for everything that a person can fix. Its text is shown on the page."""


class Problem(Exception):
    def __init__(self, text: str, status: int = 400):
        super().__init__(text)
        self.status = status         # the HTTP status of the reply
