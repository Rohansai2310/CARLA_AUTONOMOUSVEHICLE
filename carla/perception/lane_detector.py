import cv2
import numpy as np

from perception.perception_data import PerceptionData


class LaneDetector:

    def __init__(self, show_debug=False):

        self.previous_lane_center = None
        self.alpha = 0.2
        self.show_debug = show_debug

    def region_of_interest(self, edges):

        height, width = edges.shape

        triangle = np.array([[
            (50, height),
            (width - 50, height),
            (width // 2 + 200, int(height // 2.5)),
            (width // 2 - 200, int(height // 2.5))
        ]], dtype=np.int32)

        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, triangle, 255)

        roi = cv2.bitwise_and(edges, mask)

        return roi

    def update(self, frame):

        try:

            perception = PerceptionData()

            if frame is None:
                return perception

            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            edges = cv2.Canny(blur, 50, 150)
            edges = self.region_of_interest(edges)

            lines = cv2.HoughLinesP(
                edges,
                rho=2,
                theta=np.pi / 180,
                threshold=100,
                minLineLength=40,
                maxLineGap=5
            )

            h, w = edges.shape

            line_image = np.zeros((h, w, 3), dtype=np.uint8)

            left_x_coords = []
            right_x_coords = []

            if lines is not None:

                for line in lines:

                    if len(line) == 1:
                        x1, y1, x2, y2 = line[0]
                    else:
                        x1, y1, x2, y2 = line

                    if x2 == x1:
                        continue

                    slope = (y2 - y1) / (x2 - x1)

                    if abs(slope) < 0.8:
                        continue

                    if abs(slope) > 5.0:
                        continue

                    if slope < 0:

                        left_x_coords.extend([x1, x2])

                        cv2.line(
                            line_image,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            3
                        )

                    else:

                        right_x_coords.extend([x1, x2])

                        cv2.line(
                            line_image,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            3
                        )

            left_lane_x = None
            right_lane_x = None

            if left_x_coords:

                left_lane_x = sum(left_x_coords) / len(left_x_coords)

                cv2.line(
                    line_image,
                    (int(left_lane_x), h),
                    (int(left_lane_x), h // 2),
                    (255, 0, 0),
                    5
                )

            if right_x_coords:

                right_lane_x = sum(right_x_coords) / len(right_x_coords)

                cv2.line(
                    line_image,
                    (int(right_lane_x), h),
                    (int(right_lane_x), h // 2),
                    (0, 0, 255),
                    5
                )

            lane_width_pixels = 300
            new_lane_center = None

            if left_lane_x is not None and right_lane_x is not None:

                new_lane_center = (left_lane_x + right_lane_x) / 2

            elif left_lane_x is not None:

                new_lane_center = left_lane_x + lane_width_pixels / 2

            elif right_lane_x is not None:

                new_lane_center = right_lane_x - lane_width_pixels / 2

            if new_lane_center is not None:

                if self.previous_lane_center is None:
                    self.previous_lane_center = new_lane_center

                smoothed_center = (
                    self.alpha * new_lane_center
                    +
                    (1 - self.alpha) * self.previous_lane_center
                )

                self.previous_lane_center = smoothed_center

                perception.lane_center = smoothed_center

                lane_error = smoothed_center - (w / 2)

                perception.lane_angle = np.degrees(
                    np.arctan2(lane_error, h)
                )

                if left_lane_x is not None and right_lane_x is not None:
                    perception.lane_confidence = 1.0
                elif left_lane_x is not None or right_lane_x is not None:
                    perception.lane_confidence = 0.7
                else:
                    perception.lane_confidence = 0.0

                cv2.circle(
                    line_image,
                    (int(smoothed_center), int(h * 0.75)),
                    10,
                    (0, 255, 255),
                    -1
                )

            else:

                perception.lane_center = w / 2
                perception.lane_angle = 0.0
                perception.lane_confidence = 0.0

            combined = cv2.addWeighted(
                frame,
                0.8,
                line_image,
                1.0,
                0
            )

            cv2.putText(
                combined,
                f"Lane Center : {perception.lane_center:.1f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                combined,
                f"Lane Angle : {perception.lane_angle:.2f}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                combined,
                f"Confidence : {perception.lane_confidence:.2f}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            if self.show_debug:
                cv2.imshow("Lane Detection", combined)
                cv2.waitKey(1)

            return perception

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise
