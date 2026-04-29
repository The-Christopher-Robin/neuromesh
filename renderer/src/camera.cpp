#include "camera.h"
#include <algorithm>
#include <cmath>

Camera::Camera(float distance, float yaw, float pitch)
    : distance_(distance), yaw_(yaw), pitch_(pitch),
      target_(0.0f, 0.2f, 0.0f), fov_(45.0f),
      near_plane_(0.01f), far_plane_(100.0f) {}

glm::mat4 Camera::get_view_matrix() const {
    glm::vec3 pos = get_position();
    return glm::lookAt(pos, target_, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 Camera::get_projection_matrix(float aspect_ratio) const {
    return glm::perspective(glm::radians(fov_), aspect_ratio, near_plane_, far_plane_);
}

glm::vec3 Camera::get_position() const {
    float rad_yaw = glm::radians(yaw_);
    float rad_pitch = glm::radians(pitch_);
    float x = distance_ * cos(rad_pitch) * sin(rad_yaw);
    float y = distance_ * sin(rad_pitch);
    float z = distance_ * cos(rad_pitch) * cos(rad_yaw);
    return target_ + glm::vec3(x, y, z);
}

void Camera::orbit(float dx, float dy) {
    yaw_ += dx * 0.3f;
    pitch_ += dy * 0.3f;
    pitch_ = std::clamp(pitch_, -89.0f, 89.0f);
}

void Camera::zoom(float delta) {
    distance_ -= delta * 0.1f;
    distance_ = std::clamp(distance_, 0.3f, 20.0f);
}

void Camera::pan(float dx, float dy) {
    float rad_yaw = glm::radians(yaw_);
    glm::vec3 right(cos(rad_yaw), 0.0f, -sin(rad_yaw));
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    target_ += right * dx * 0.002f * distance_;
    target_ += up * dy * 0.002f * distance_;
}

void Camera::reset() {
    distance_ = 2.0f;
    yaw_ = 0.0f;
    pitch_ = 15.0f;
    target_ = glm::vec3(0.0f, 0.2f, 0.0f);
}
