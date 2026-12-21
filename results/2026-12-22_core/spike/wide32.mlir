func.func @blk(%w: memref<?xi8>, %q: memref<?xi8>, %n: index) -> i32 {
 %c0=arith.constant 0:index
 %c32=arith.constant 32:index
 %c128=arith.constant 128:index
 %m=arith.constant dense<3>:vector<32xi8>
 %s2=arith.constant dense<2>:vector<32xi8>
 %s4=arith.constant dense<4>:vector<32xi8>
 %s6=arith.constant dense<6>:vector<32xi8>
 %z=arith.constant dense<0>:vector<16xi32>
 %r=scf.for %i=%c0 to %n step %c128 iter_args(%a=%z)->(vector<16xi32>) {
  %wi=arith.divui %i,%c128:index
  %wo=arith.muli %wi,%c32:index
  %po0=arith.constant 0:index
  %wp0=arith.addi %wo,%po0:index
  %b0=vector.load %w[%wp0]:memref<?xi8>,vector<32xi8>
  %u0_0=arith.andi %b0,%m:vector<32xi8>
  %qo0_0=arith.constant 0:index
  %qi0_0=arith.addi %i,%qo0_0:index
  %q0_0=vector.load %q[%qi0_0]:memref<?xi8>,vector<32xi8>
  %ue0_0=arith.extui %u0_0:vector<32xi8> to vector<32xi16>
  %qe0_0=arith.extsi %q0_0:vector<32xi8> to vector<32xi16>
  %p0_0=arith.muli %ue0_0,%qe0_0:vector<32xi16>
  %sh0_1=arith.shrui %b0,%s2:vector<32xi8>
  %u0_1=arith.andi %sh0_1,%m:vector<32xi8>
  %qo0_1=arith.constant 32:index
  %qi0_1=arith.addi %i,%qo0_1:index
  %q0_1=vector.load %q[%qi0_1]:memref<?xi8>,vector<32xi8>
  %ue0_1=arith.extui %u0_1:vector<32xi8> to vector<32xi16>
  %qe0_1=arith.extsi %q0_1:vector<32xi8> to vector<32xi16>
  %p0_1=arith.muli %ue0_1,%qe0_1:vector<32xi16>
  %t0=arith.addi %p0_0,%p0_1:vector<32xi16>
  %sh0_2=arith.shrui %b0,%s4:vector<32xi8>
  %u0_2=arith.andi %sh0_2,%m:vector<32xi8>
  %qo0_2=arith.constant 64:index
  %qi0_2=arith.addi %i,%qo0_2:index
  %q0_2=vector.load %q[%qi0_2]:memref<?xi8>,vector<32xi8>
  %ue0_2=arith.extui %u0_2:vector<32xi8> to vector<32xi16>
  %qe0_2=arith.extsi %q0_2:vector<32xi8> to vector<32xi16>
  %p0_2=arith.muli %ue0_2,%qe0_2:vector<32xi16>
  %t1=arith.addi %t0,%p0_2:vector<32xi16>
  %sh0_3=arith.shrui %b0,%s6:vector<32xi8>
  %u0_3=arith.ori %sh0_3,%sh0_3:vector<32xi8>
  %qo0_3=arith.constant 96:index
  %qi0_3=arith.addi %i,%qo0_3:index
  %q0_3=vector.load %q[%qi0_3]:memref<?xi8>,vector<32xi8>
  %ue0_3=arith.extui %u0_3:vector<32xi8> to vector<32xi16>
  %qe0_3=arith.extsi %q0_3:vector<32xi8> to vector<32xi16>
  %p0_3=arith.muli %ue0_3,%qe0_3:vector<32xi16>
  %t2=arith.addi %t1,%p0_3:vector<32xi16>
  %l=vector.shuffle %t2,%t2[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]:vector<32xi16>,vector<32xi16>
  %h=vector.shuffle %t2,%t2[16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]:vector<32xi16>,vector<32xi16>
  %le=arith.extsi %l:vector<16xi16> to vector<16xi32>
  %he=arith.extsi %h:vector<16xi16> to vector<16xi32>
  %x=arith.addi %le,%he:vector<16xi32>
  %y=arith.addi %a,%x:vector<16xi32>
  scf.yield %y:vector<16xi32>
 }
 %s=vector.reduction <add>,%r:vector<16xi32> into i32
 return %s:i32
}