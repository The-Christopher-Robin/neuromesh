#include "renderer.h"
#include <glad/glad.h>
#include <fstream>
#include <sstream>
#include <iostream>
#include <glm/gtc/type_ptr.hpp>

bool ShaderProgram::load(const std::string& vert_path, const std::string& frag_path) {
    std::string vert_src = read_file(vert_path);
    std::string frag_src = read_file(frag_path);

    if (vert_src.empty() || frag_src.empty()) {
        std::cerr << "Failed to read shader files" << std::endl;
        return false;
    }

    unsigned int vert = compile_shader(vert_src, GL_VERTEX_SHADER);
    unsigned int frag = compile_shader(frag_src, GL_FRAGMENT_SHADER);

    if (vert == 0 || frag == 0) return false;

    program_id_ = glCreateProgram();
    glAttachShader(program_id_, vert);
    glAttachShader(program_id_, frag);
    glLinkProgram(program_id_);

    int success;
    glGetProgramiv(program_id_, GL_LINK_STATUS, &success);
    if (!success) {
        char log[512];
        glGetProgramInfoLog(program_id_, 512, nullptr, log);
        std::cerr << "Shader link error: " << log << std::endl;
        return false;
    }

    glDeleteShader(vert);
    glDeleteShader(frag);
    return true;
}

void ShaderProgram::use() const {
    glUseProgram(program_id_);
}

void ShaderProgram::set_mat4(const std::string& name, const glm::mat4& mat) const {
    glUniformMatrix4fv(glGetUniformLocation(program_id_, name.c_str()),
                       1, GL_FALSE, glm::value_ptr(mat));
}

void ShaderProgram::set_vec3(const std::string& name, const glm::vec3& vec) const {
    glUniform3fv(glGetUniformLocation(program_id_, name.c_str()), 1, glm::value_ptr(vec));
}

void ShaderProgram::set_float(const std::string& name, float value) const {
    glUniform1f(glGetUniformLocation(program_id_, name.c_str()), value);
}

void ShaderProgram::cleanup() {
    if (program_id_) {
        glDeleteProgram(program_id_);
        program_id_ = 0;
    }
}

unsigned int ShaderProgram::compile_shader(const std::string& source, unsigned int type) {
    unsigned int shader = glCreateShader(type);
    const char* src = source.c_str();
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    int success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[512];
        glGetShaderInfoLog(shader, 512, nullptr, log);
        std::cerr << "Shader compile error: " << log << std::endl;
        return 0;
    }
    return shader;
}

std::string ShaderProgram::read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Cannot open file: " << path << std::endl;
        return "";
    }
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}
