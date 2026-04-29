#pragma once
#include <string>
#include <glm/glm.hpp>

class ShaderProgram {
public:
    ShaderProgram() = default;
    bool load(const std::string& vert_path, const std::string& frag_path);
    void use() const;
    void set_mat4(const std::string& name, const glm::mat4& mat) const;
    void set_vec3(const std::string& name, const glm::vec3& vec) const;
    void set_float(const std::string& name, float value) const;
    unsigned int get_id() const { return program_id_; }
    void cleanup();

private:
    unsigned int program_id_ = 0;
    unsigned int compile_shader(const std::string& source, unsigned int type);
    std::string read_file(const std::string& path);
};
