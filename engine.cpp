#include <bits/stdc++.h>
using namespace std;

class Value {
public:
    float data;
    float grad;
    vector<shared_ptr<Value>> children;
    string operation;
    function<void()> _backward;

    Value(float data,
          vector<shared_ptr<Value>> children = {},
          string op = "")
        : data(data), grad(0.0f), children(children), operation(op),
          _backward([]() {}) {}

    void build_topo(Value* v, vector<Value*>&topo, unordered_set<Value*>& visited){
        if(visited.count(v)>0){
            return;
        }

        visited.insert(v);

        for(int i=0; i < v->children.size(); i++){
            Value* child = v->children[i].get();
            build_topo(child, topo, visited);
        }

        topo.push_back(v);
    }

    void backward(){
        vector<Value*> topo;
        unordered_set<Value*> visited;

        build_topo(this, topo, visited);

        grad = 1.0f;


        for(int i=topo.size()-1; i>=0; i--){
            Value* v = topo[i];
            v->_backward();
        }
    }

};

using ValuePtr = shared_ptr<Value>;

ValuePtr value(float x) {
    return make_shared<Value>(x);
}

// ---------- core operations ----------

ValuePtr operator+(ValuePtr a, ValuePtr b) {
    auto out = make_shared<Value>(a->data + b->data, vector<ValuePtr>{a, b}, "+");
    Value* o = out.get();
    out->_backward = [a, b, o]() {
        a->grad += o->grad;
        b->grad += o->grad;
    };
    return out;
}

ValuePtr operator*(ValuePtr a, ValuePtr b) {
    auto out = make_shared<Value>(a->data * b->data, vector<ValuePtr>{a, b}, "*");
    Value* o = out.get();
    out->_backward = [a, b, o]() {
        a->grad += b->data * o->grad;
        b->grad += a->data * o->grad;
    };
    return out;
}

ValuePtr pow(ValuePtr a, float n) {
    auto out = make_shared<Value>(std::pow(a->data, n), vector<ValuePtr>{a},
                                  "**" + to_string(n));
    Value* o = out.get();
    out->_backward = [a, n, o]() {
        a->grad += n * std::pow(a->data, n - 1) * o->grad;
    };
    return out;
}

ValuePtr relu(ValuePtr a) {
    auto out = make_shared<Value>(a->data < 0 ? 0.0f : a->data,
                                  vector<ValuePtr>{a}, "ReLU");
    Value* o = out.get();
    out->_backward = [a, o]() {
        a->grad += (o->data > 0) * o->grad;
    };
    return out;
}

// ---------- derived operations ----------

ValuePtr operator+(ValuePtr a, float b)    { return a + value(b); }
ValuePtr operator+(float a, ValuePtr b)    { return value(a) + b; }

ValuePtr operator*(ValuePtr a, float b)    { return a * value(b); }
ValuePtr operator*(float a, ValuePtr b)    { return value(a) * b; }

ValuePtr operator-(ValuePtr a)             { return a * -1.0f; }

ValuePtr operator-(ValuePtr a, ValuePtr b) { return a + (-b); }
ValuePtr operator-(ValuePtr a, float b)    { return a + (-b); }
ValuePtr operator-(float a, ValuePtr b)    { return a + (-b); }

ValuePtr operator/(ValuePtr a, ValuePtr b) { return a * pow(b, -1.0f); }
ValuePtr operator/(ValuePtr a, float b)    { return a * pow(value(b), -1.0f); }
ValuePtr operator/(float a, ValuePtr b)    { return a * pow(b, -1.0f); }

ostream& operator<<(ostream& os, const ValuePtr& v) {
    return os << "Value(data=" << v->data << ", grad=" << v->grad << ")";
}

// ---------- test ----------

int main() {
    auto a = value(4.0f);
    auto b = value(2.0f);
    auto c = relu((a - b) / b + 3.0f * a);

    c->backward();

    cout << c << endl;  // Value(data=13, grad=1)
    cout << a << endl;  // Value(data=4, grad=3.5)
    cout << b << endl;  // Value(data=2, grad=-1)
}