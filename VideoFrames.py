

class VideoFrames:
    frames = []
    batch_number = 0
    last_batch = -1
    cleanup_number = 0

    def set_last_batch(self, total_frame, batch):
        self.last_batch = int(total_frame/batch)

    def add_frames(self, new_frames):
        self.frames.append(new_frames)

    def to_init(self):
        self.batch_number = 0
        self.frames = []
        self.last_batch = -1
        self.cleanup_number = 0

    def get_next_batch(self):
        len_frames = len(self.frames)
        if len_frames > self.batch_number:
            self.batch_number += 1

    def cleanup_done_frames(self):
        if self.batch_number > 10 and self.cleanup_number < self.batch_number-4:
            for i in range(self.cleanup_number, self.batch_number-4):
                self.frames[i] = None
                self.cleanup_number = i
